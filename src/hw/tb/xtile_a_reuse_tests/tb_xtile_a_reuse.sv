`timescale 1ns/1ps

// Actual xtile_top + actual arbiter + actual CV-Wally ram_ahb.
// The testbench CPU-port driver initializes/checks RAM; no CPU core is modeled.
module tb_xtile_a_reuse;
    import cvw::*;
    parameter int INPUT_WIDTH = 32;
    parameter int ACC_WIDTH = 64;
    parameter int CHUNK_K = 8;
    parameter int COUNT_WIDTH = 16;
    parameter int BUFFER_ADDR_WIDTH = 16;
    parameter int INPUT_BUFFER_BYTES = 4096;
    parameter int WEIGHT_BUFFER_BYTES = 8 * CHUNK_K * 4;
    parameter int OUTPUT_BUFFER_BYTES = 512;
    parameter int RAM_LATENCY = 2;

    localparam int RAM_BYTES = 524288;
    localparam int WAIT_LIMIT = 500000;
    localparam logic [55:0] RAM_BASE = 56'h8000_0000;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = 64; p.AHBW = 64; p.PA_BITS = 56;
        p.USE_SRAM = 0; p.RAM_LATENCY = RAM_LATENCY;
        return p;
    endfunction
    localparam cvw_t P = make_params();

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    logic i_cfg_we = 0, i_start = 0;
    logic [63:0] i_cfg_data_in = 0;
    logic [55:0] i_a_base = 0, i_bt_base = 0, i_c_base = 0;
    logic signed [31:0] i_a_zp = 0, i_b_zp = 0;
    wire o_busy, o_done, o_error;

    wire [55:0] dma_HADDR;
    wire [1:0] dma_HTRANS;
    wire dma_HWRITE;
    wire [2:0] dma_HSIZE, dma_HBURST;
    wire [3:0] dma_HPROT;
    wire dma_HMASTLOCK;
    wire [63:0] dma_HWDATA, dma_HRDATA;
    wire [7:0] dma_HWSTRB;
    wire dma_HREADY, dma_HRESP;

    logic [55:0] cpu_HADDR = 0;
    logic [1:0] cpu_HTRANS = 0;
    logic cpu_HWRITE = 0;
    logic [2:0] cpu_HSIZE = 3, cpu_HBURST = 0;
    logic [3:0] cpu_HPROT = 4'b0011;
    logic cpu_HMASTLOCK = 0;
    logic [63:0] cpu_HWDATA = 0;
    logic [7:0] cpu_HWSTRB = 0;
    wire [63:0] cpu_HRDATA;
    wire cpu_HREADY, cpu_HRESP;

    wire [55:0] HADDR;
    wire [1:0] HTRANS;
    wire HWRITE;
    wire [2:0] HSIZE, HBURST;
    wire [3:0] HPROT;
    wire HMASTLOCK;
    wire [63:0] HWDATA, HRDATA;
    wire [7:0] HWSTRB;
    wire HREADY, HRESP;

    xtile_top #(
        .P(P), .ARRAY_ROWS(8), .ARRAY_COLUMNS(8), .CHUNK_K(CHUNK_K),
        .INPUT_WIDTH(INPUT_WIDTH), .ACC_WIDTH(ACC_WIDTH),
        .COUNT_WIDTH(COUNT_WIDTH), .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
        .INPUT_BUFFER_BYTES(INPUT_BUFFER_BYTES),
        .WEIGHT_BUFFER_BYTES(WEIGHT_BUFFER_BYTES),
        .OUTPUT_BUFFER_BYTES(OUTPUT_BUFFER_BYTES)
    ) dut (.*);
    xtile_ahb_arbiter #(.P(P)) arbiter (.*);

    // Minimal uncore-style decoder and DATA-PHASE response selection.
    wire HSELRam;
    wire [63:0] HREADRam;
    wire HRESPRam, HREADYRam;
    logic ram_active_d;
    assign HSELRam = HADDR >= RAM_BASE && HADDR < RAM_BASE + 56'(RAM_BYTES);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) ram_active_d <= 0;
        else if (HREADY) ram_active_d <= HSELRam && HTRANS[1];
    end
    assign HRDATA = ram_active_d ? HREADRam : '0;
    assign HRESP  = ram_active_d ? HRESPRam : 1'b0;
    assign HREADY = ram_active_d ? HREADYRam : 1'b1;

    // ram_ahb allocates RANGE/8 words in the supplied implementation.
    ram_ahb #(.P(P), .RANGE(RAM_BYTES), .PRELOAD(0)) ram (
        .HCLK(clk), .HRESETn(rst_n), .HSELRam,
        .HADDR, .HWRITE, .HREADY, .HTRANS, .HWDATA, .HWSTRB,
        .HREADRam, .HRESPRam, .HREADYRam
    );

    logic checking = 0;
    logic [31:0] case_pattern = 0, case_tr = 1, case_tc = 1;
    logic signed [31:0] case_azp = 0, case_bzp = 0;
    logic [31:0] completed_tiles = 0;
    logic case_at = 0, case_bt = 0;
    logic [31:0] case_m, case_n, case_k, a_bytes, bt_bytes, c_bytes;
    logic [55:0] a_base, bt_base, c_base;
    logic unsigned [31:0] dma_reads = 0, dma_writes = 0, dma_commands = 0;
    logic unsigned [31:0] captures = 0, clears = 0, wait_clocks = 0, tests = 0;

    // Independent expected command sequence, built from matrix geometry.
    localparam int MAX_COMMANDS = 4096;
    logic [55:0] expected_address [0:MAX_COMMANDS-1];
    logic expected_write [0:MAX_COMMANDS-1];
    logic [2:0] expected_size [0:MAX_COMMANDS-1];
    logic [31:0] expected_count [0:MAX_COMMANDS-1];
    logic [31:0] expected_rows [0:MAX_COMMANDS-1];
    logic [1:0] expected_buffer [0:MAX_COMMANDS-1];
    logic [55:0] expected_stride [0:MAX_COMMANDS-1];
    logic [31:0] expected_commands = 0;
    logic [31:0] checked_commands = 0, active_command = 0;
    logic command_active = 0;
    logic [31:0] bus_beats = 0, buffer_beats = 0;
    logic [31:0] packed_reads = 0, native_reads = 0, baseline_reads = 0;
    logic [31:0] c_source_beats = 0, baseline_writes = 0;
    logic [31:0] packed_c_writes = 0, native_c_writes = 0, int64_c_writes = 0;
    logic dma_bus_pending = 0, pending_write = 0;
    logic [55:0] pending_address;
    logic [2:0] pending_size;
    logic [63:0] pending_expected_data, pending_mask;
    logic [7:0] pending_strobe;
    logic [31:0] monitor_row, monitor_beat, monitor_bytes;
    logic [55:0] monitor_address;
    logic [63:0] monitor_data;
    logic [31:0] a_commands=0,bt_commands=0,a_reads=0,bt_reads=0;
    logic [31:0] tracked_a_row=0;
    logic feed_armed=0,feed_active=0,feed_reuse=0;
    logic [31:0] feed_cycle=0,feed_k_start=0,feed_depth=0;
    logic [31:0] feed_rows=0,feed_columns=0,feed_total=0;
    logic expected_lane_enable;
    logic [31:0] expected_lane_offset,expected_local_k;



    localparam logic signed [127:0] I64_MIN = -128'sd9223372036854775808;
    localparam logic signed [127:0] I64_MAX =  128'sd9223372036854775807;

    function automatic logic signed [31:0] a_value(input logic [31:0] r,k);
        logic signed [31:0] v;
        case (case_pattern)
            1: return $signed(r*32'd2+k+32'd1);
            2: return (((r+k)&32'd1) != 32'd0) ? -32'sd128 : 32'sd127;
            3,5,12: return 32'sh8000_0000;
            4,6,7,8,11,13,14: return 32'sh7fff_ffff;
            9: return -32'sd128;
            10: return 32'sd1073741824;
            default: begin
                v=$signed((r*32'd7+k*32'd3)%32'd17)-32'sd8;
                return case_at ? v*32'sd65537 : v;
            end
        endcase
    endfunction
    function automatic logic signed [31:0] bt_value(input logic [31:0] c,k);
        logic signed [31:0] v;
        case (case_pattern)
            1: return $signed(32'd5+k*32'd2+c);
            2: return (((c+k)&32'd1) != 32'd0) ? 32'sd127 : -32'sd128;
            3: return 32'sh8000_0000;
            4: return 32'sh7fff_ffff;
            5: return (k<32'd2) ? 32'sh8000_0000 : 32'sh7fff_ffff;
            6: return (c==32'd0) ? 32'sh8000_0000 : 32'sh7fff_ffff;
            7: return (k<32'd8) ? 32'sh8000_0000 : 32'sh7fff_ffff;
            8: return 32'sd127;
            9,12: return 32'sh7fff_ffff;
            10: return 32'sd1073741824;
            11: return 32'sd536870912;
            13: return 32'sh8000_0000;
            14: return (c<32'd8)?32'sh8000_0000:32'sh7fff_ffff;
            default: begin
                v=$signed((c*32'd5+k*32'd2)%32'd19)-32'sd9;
                return case_bt ? v*32'sd257 : v;
            end
        endcase
    endfunction
    function automatic logic signed [63:0] golden_c(input logic [31:0] r,c);
        logic signed [127:0] sum,av,bv;
        sum=0;
        for (int k=0;k<32'(case_k);k++) begin
            av=128'($signed(a_value(r,32'(k))))-128'($signed(case_azp));
            bv=128'($signed(bt_value(c,32'(k))))-128'($signed(case_bzp));
            sum += av*bv;
        end
        return 64'(sum);
    endfunction
    // Exact per-MAC overflow policy; final cancellation does not excuse overflow.
    function automatic logic [31:0] fault_k(input logic [31:0] r,c);
        logic signed [127:0] sum,av,bv,product,next_sum;
        sum=0;
        for (int k=0;k<32'(case_k);k++) begin
            av=128'($signed(a_value(r,32'(k))))-128'($signed(case_azp));
            bv=128'($signed(bt_value(c,32'(k))))-128'($signed(case_bzp));
            product=av*bv; next_sum=sum+product;
            if (product<I64_MIN || product>I64_MAX || next_sum<I64_MIN || next_sum>I64_MAX)
                return 32'(k);
            sum=next_sum;
        end
        return 32'hffff_ffff;
    endfunction

    // Byte expected at a packed matrix offset: kind 0=A, 1=BT, 2=C.
    function automatic logic [7:0] matrix_byte(
        input logic [1:0] kind,
        input logic [31:0] offset
    );
        logic [31:0] width_bytes, element, within_element, row, col, tile_index, tile_cols;
        logic [63:0] value;
        width_bytes = kind==0 ? a_bytes : (kind==1 ? bt_bytes : c_bytes);
        element = offset/width_bytes;
        within_element = offset%width_bytes;
        case(kind)
            0: value = 64'(a_value(element/case_k,element%case_k));
            1: value = 64'(bt_value(element/case_k,element%case_k));
            default: begin
                row=element/case_n; col=element%case_n;
                tile_cols=(case_n+case_tc-1)/case_tc;
                tile_index=(row/case_tr)*tile_cols+(col/case_tc);
                if (tile_index>=completed_tiles) return 8'ha5;
                value=golden_c(row,col);
            end
        endcase
        return value[within_element*8 +: 8];
    endfunction

    task automatic tick;
        @(posedge clk); #2;
    endtask

    // AHB single transfers: sample read data BEFORE NBA at completion, drive
    // new stimulus AFTER rising edges. The actual CPU core is not instantiated.
    task automatic cpu_write64(input logic [55:0] address, input logic [63:0] data);
        cpu_HADDR=address; cpu_HWRITE=1; cpu_HSIZE=3; cpu_HTRANS=2'b10;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        #2;
        cpu_HTRANS=0; cpu_HWDATA=data; cpu_HWSTRB=8'hff;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        if(cpu_HRESP !== 1'b0) $fatal(1,"CPU-port RAM write error");
        #2; cpu_HWSTRB=0;
    endtask
    task automatic cpu_read64(input logic [55:0] address, output logic [63:0] data);
        cpu_HADDR=address; cpu_HWRITE=0; cpu_HSIZE=3; cpu_HTRANS=2'b10;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        #2; cpu_HTRANS=0;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        if(cpu_HRESP !== 1'b0) $fatal(1,"CPU-port RAM read error");
        data=cpu_HRDATA;
        #2;
    endtask

    // Fill through AHB, including guard bytes around each matrix.
    task automatic fill_region(
        input logic [1:0] kind,
        input logic [55:0] address,
        input logic [31:0] bytes
    );
        logic [55:0] first,last,byte_address;
        logic [63:0] data;
        first=(address & ~56'd7)-56'd8;
        last=(address+56'(bytes)+56'd7)&~56'd7;
        for(logic [55:0] p=first;p<last+56'd16;p+=56'd8) begin
            data=64'ha5a5_a5a5_a5a5_a5a5;
            if(kind!=2) begin
                for(int b=0;b<8;b++) begin
                    byte_address=p+56'(b);
                    if(byte_address>=address && byte_address<address+56'(bytes))
                        data[b*8 +: 8]=matrix_byte(kind,32'(byte_address-address));
                end
            end
            cpu_write64(p,data);
        end
    endtask
    task automatic check_region(
        input logic [1:0] kind,
        input logic [55:0] address,
        input logic [31:0] bytes
    );
        logic [55:0] first,last,byte_address;
        logic [63:0] got,want;
        first=(address & ~56'd7)-56'd8;
        last=(address+56'(bytes)+56'd7)&~56'd7;
        for(logic [55:0] p=first;p<last+56'd16;p+=56'd8) begin
            want=64'ha5a5_a5a5_a5a5_a5a5;
            for(int b=0;b<8;b++) begin
                byte_address=p+56'(b);
                if(byte_address>=address && byte_address<address+56'(bytes))
                    want[b*8 +: 8]=matrix_byte(kind,32'(byte_address-address));
            end
            cpu_read64(p,got);
            if(got !== want)
                $fatal(1,"RAM mismatch kind=%0d address=%h got=%h expected=%h",kind,p,got,want);
        end
    endtask

    function automatic logic [63:0] configuration(
        input logic [31:0] m,n,k,tr,tc,
        input logic at,bt
    );
        logic [63:0] value;
        value=0;
        value[0]=at; value[1]=bt;
        value[4:2]=3'(tr-1); value[7:5]=3'(tc-1);
        value[17:8]=10'(m); value[27:18]=10'(n); value[37:28]=10'(k);
        return value;
    endfunction
    task automatic write_configuration(input logic [63:0] value);
        tick(); i_cfg_data_in=value; i_cfg_we=1;
        tick(); i_cfg_we=0;
    endtask

    // Independent eligibility model: sizes/counts derive from command semantics.
    function automatic logic reference_a_reuse(input logic [31:0] rows);
        logic [63:0] row_bytes,strip_bytes,transfers,limit,span;
        row_bytes=64'(case_k)*64'(a_bytes);strip_bytes=64'(rows)*row_bytes;
        transfers=64'(case_k);
        if((row_bytes%64'd8==0)&&(a_base%56'd8==0)) transfers=row_bytes/64'd8;
        limit=64'd1<<COUNT_WIDTH;span=64'd1<<BUFFER_ADDR_WIDTH;
        return (rows!=0)&&(case_k!=0)&&
            strip_bytes<=64'(INPUT_BUFFER_BYTES)&&strip_bytes<=span&&
            transfers<limit&&64'(rows)<limit;
    endfunction

    task automatic queue_command(
        input logic [55:0] address,
        input logic write,
        input logic [2:0] size,
        input logic [31:0] count, rows,
        input logic [1:0] buffer_select,
        input logic [55:0] stride
    );
        if (expected_commands >= 32'(MAX_COMMANDS))
            $fatal(1,"Expected-command queue capacity exceeded");
        expected_address[expected_commands] = address;
        expected_write[expected_commands] = write;
        expected_size[expected_commands] = size;
        expected_count[expected_commands] = count;
        expected_rows[expected_commands] = rows;
        expected_buffer[expected_commands] = buffer_select;
        expected_stride[expected_commands] = stride;
        expected_commands++;
    endtask

    task automatic queue_operand_load(
        input logic [55:0] address,
        input logic [31:0] element_bytes, depth, rows,
        input logic [1:0] buffer_select,
        input logic [55:0] stride
    );
        logic [31:0] row_bytes, transfer_bytes;
        logic [2:0] size;
        row_bytes = element_bytes * depth;
        // Divisibility and absolute addresses define the expected policy.
        // Do not derive the expectation from DUT packing helper signals.
        transfer_bytes = element_bytes;
        if ((P.AHBW == 64) && (row_bytes != 0) && (row_bytes % 8 == 0) &&
            (address % 8 == 0) && ((rows == 1) || (stride % 8 == 0)))
            transfer_bytes = 8;
        case (transfer_bytes)
            1: size = 3'd0;
            4: size = 3'd2;
            8: size = 3'd3;
            default: $fatal(1,"Unsupported reference transfer width");
        endcase
        queue_command(address,1'b0,size,row_bytes/transfer_bytes,rows,buffer_select,stride);
        baseline_reads += rows * depth;
    endtask

    task automatic queue_c_store(
        input logic [55:0] address,
        input logic [31:0] element_bytes, columns, rows,
        input logic [55:0] stride
    );
        logic [31:0] transfer_bytes;
        transfer_bytes=element_bytes;
        if ((P.AHBW==64) && (element_bytes==4) && (columns!=0) &&
            (columns%2==0) && (address%8==0) && ((rows==1)||(stride%8==0)))
            transfer_bytes=8;
        queue_command(address,1'b1,(transfer_bytes==8)?3'd3:3'd2,
            columns*element_bytes/transfer_bytes,rows,2'd2,stride);
        baseline_writes+=rows*columns;
    endtask

    task automatic check_active_command_complete;
        if (command_active) begin
            if(dma_bus_pending) $fatal(1,"Command completed with an outstanding AHB data phase");
            if(expected_write[active_command] &&
                c_source_beats!=expected_count[active_command]*expected_rows[active_command])
                $fatal(1,"Command %0d C-buffer handshakes=%0d expected=%0d",active_command,c_source_beats,
                    expected_count[active_command]*expected_rows[active_command]);
            if (bus_beats != expected_count[active_command]*expected_rows[active_command])
                $fatal(1,"Command %0d bus beats=%0d expected=%0d",active_command,bus_beats,
                    expected_count[active_command]*expected_rows[active_command]);
            if (!expected_write[active_command] &&
                buffer_beats != expected_count[active_command]*expected_rows[active_command])
                $fatal(1,"Command %0d buffer loads=%0d expected=%0d",active_command,buffer_beats,
                    expected_count[active_command]*expected_rows[active_command]);
        end
    endtask

    // Exact command order, AHB address/size sequence, and DMA-to-buffer bytes.
    always @(posedge clk) begin
        if(rst_n) begin
            if($isunknown({o_busy,o_done,o_error,dma_HTRANS,HREADY}))
                $fatal(1,"Unknown control output after reset");
            if(HREADY && HTRANS[1] && !HSELRam)
                $fatal(1,"AHB request outside test RAM: %h",HADDR);
            if(checking) begin
                if(dma_bus_pending && HREADY) begin
                    if(HRESP) $fatal(1,"DMA AHB error at %h",pending_address);
                    if(pending_write) begin
                        monitor_bytes=32'd1<<pending_size;
                        pending_expected_data=64'd0;
                        for(int byte_index=0;byte_index<8;byte_index++) begin
                            if(32'(byte_index)<monitor_bytes)
                                pending_expected_data[byte_index*8 +: 8]=
                                    matrix_byte(2'd2,32'(pending_address-c_base)+32'(byte_index));
                        end
                        pending_mask=(monitor_bytes==8)?64'hffff_ffff_ffff_ffff:64'h0000_0000_ffff_ffff;
                        pending_strobe=8'(((32'd1<<monitor_bytes)-32'd1)<<pending_address[2:0]);
                        if(((HWDATA>>(8*32'(pending_address[2:0])))&pending_mask)!==pending_expected_data ||
                            HWSTRB!==pending_strobe)
                            $fatal(1,"AHB C data/strobes: address=%h data=%h expected=%h strobes=%h/%h",
                                pending_address,HWDATA,pending_expected_data,HWSTRB,pending_strobe);
                    end
                    dma_bus_pending=0;
                end
                if(!HREADY) wait_clocks++;
                if(dut.w_dma_cmd_valid && dut.w_dma_cmd_ready) begin
                    check_active_command_complete();
                    if (checked_commands >= expected_commands)
                        $fatal(1,"Unexpected extra DMA command");
                    active_command = checked_commands;
                    if (dut.w_dma_cmd_address !== expected_address[active_command] ||
                        dut.w_dma_cmd_write !== expected_write[active_command] ||
                        dut.w_dma_cmd_size !== expected_size[active_command] ||
                        32'(dut.w_dma_cmd_count) !== expected_count[active_command] ||
                        32'(dut.w_dma_cmd_rows) !== expected_rows[active_command] ||
                        dut.w_dma_cmd_buffer !== expected_buffer[active_command] ||
                        dut.w_dma_cmd_row_stride !== expected_stride[active_command]) begin
                        $display("Expected command %0d: address=%h write=%b size=%0d count=%0d rows=%0d buffer=%0d stride=%0d",
                            active_command,expected_address[active_command],expected_write[active_command],
                            expected_size[active_command],expected_count[active_command],expected_rows[active_command],
                            expected_buffer[active_command],expected_stride[active_command]);
                        $display("Actual: address=%h write=%b size=%0d count=%0d rows=%0d buffer=%0d stride=%0d",
                            dut.w_dma_cmd_address,dut.w_dma_cmd_write,dut.w_dma_cmd_size,dut.w_dma_cmd_count,
                            dut.w_dma_cmd_rows,dut.w_dma_cmd_buffer,dut.w_dma_cmd_row_stride);
                        $fatal(1,"DMA command mismatch");
                    end
                    if(!expected_write[active_command] && expected_buffer[active_command]==2'd0) begin
                        a_commands++;
                        tracked_a_row=32'((expected_address[active_command]-a_base)/(56'(case_k)*56'(a_bytes)));
                    end
                    if(!expected_write[active_command] && expected_buffer[active_command]==2'd1) begin
                        bt_commands++;
                        if(feed_armed) $fatal(1,"Next BT command arrived before prior feed completed");
                        feed_rows=((case_m-tracked_a_row)<case_tr)?case_m-tracked_a_row:case_tr;
                        feed_columns=expected_rows[active_command];
                        feed_depth=(expected_count[active_command]*(32'd1<<expected_size[active_command]))/bt_bytes;
                        feed_k_start=32'(((expected_address[active_command]-bt_base)/56'(bt_bytes))%56'(case_k));
                        feed_reuse=reference_a_reuse(feed_rows);
                        feed_total=feed_depth+((feed_rows>feed_columns)?feed_rows:feed_columns)-32'd1;
                        feed_cycle=0;feed_active=0;feed_armed=1;
                    end
                    checked_commands++; dma_commands++;
                    command_active=1; bus_beats=0; buffer_beats=0; c_source_beats=0;
                end
                if(dut.w_c_buf_capture) captures++;
                if(dut.w_xtile_arr_overflow && dut.w_c_buf_capture)
                    $fatal(1,"Overflowing tile was captured");
                if(dut.w_xtile_arr_overflow && dut.w_dma_cmd_valid && dut.w_dma_cmd_write)
                    $fatal(1,"Overflowing tile issued a C-store command");
                if(dut.w_xtile_arr_clear_acc) clears++;
                if(arbiter.owner && HREADY && HTRANS[1]) begin
                    if(!command_active) $fatal(1,"DMA bus activity without a command");
                    if(bus_beats >= expected_count[active_command]*expected_rows[active_command])
                        $fatal(1,"Too many DMA bus transfers in command %0d",active_command);
                    if(HTRANS !== 2'b10 || HBURST !== 3'b000 || HMASTLOCK !== 1'b0)
                        $fatal(1,"Expected unlocked SINGLE/NONSEQ DMA transfers");
                    monitor_bytes=32'd1<<expected_size[active_command];
                    monitor_row=bus_beats/expected_count[active_command];
                    monitor_beat=bus_beats%expected_count[active_command];
                    monitor_address=expected_address[active_command]+
                        56'(monitor_row)*expected_stride[active_command]+56'(monitor_beat*monitor_bytes);
                    if(HADDR !== monitor_address || HSIZE !== expected_size[active_command] ||
                       HWRITE !== expected_write[active_command])
                        $fatal(1,"Command %0d beat %0d: address=%h/%h size=%0d/%0d write=%b/%b",
                            active_command,bus_beats,HADDR,monitor_address,HSIZE,expected_size[active_command],
                            HWRITE,expected_write[active_command]);
                    dma_bus_pending=1;pending_address=HADDR;pending_write=HWRITE;pending_size=HSIZE;
                    if(HWRITE) begin
                        dma_writes++;
                        if(c_bytes==8) int64_c_writes++;
                        else if(HSIZE==3'd3) packed_c_writes++;
                        else native_c_writes++;
                    end else begin
                        dma_reads++;
                        if(expected_buffer[active_command]==2'd0) a_reads++;
                        else if(expected_buffer[active_command]==2'd1) bt_reads++;
                        if(HSIZE==3'd3) packed_reads++;
                        else native_reads++;
                    end
                    bus_beats++;
                end
                if(dut.w_dma_read_valid && dut.w_dma_read_ready) begin
                    if(!command_active || expected_write[active_command])
                        $fatal(1,"Unexpected buffer-load handshake");
                    if(buffer_beats >= expected_count[active_command]*expected_rows[active_command] ||
                       buffer_beats >= bus_beats)
                        $fatal(1,"Extra buffer load or load before AHB address acceptance");
                    monitor_bytes=32'd1<<expected_size[active_command];
                    monitor_row=buffer_beats/expected_count[active_command];
                    monitor_beat=buffer_beats%expected_count[active_command];
                    monitor_address=expected_address[active_command]+
                        56'(monitor_row)*expected_stride[active_command]+56'(monitor_beat*monitor_bytes);
                    monitor_data=64'd0;
                    for(int byte_index=0;byte_index<8;byte_index++) begin
                        if(32'(byte_index)<monitor_bytes)
                            monitor_data[byte_index*8 +: 8]=matrix_byte(expected_buffer[active_command],
                                32'(monitor_address-(expected_buffer[active_command]==0?a_base:bt_base))+32'(byte_index));
                    end
                    if(dut.w_dma_buffer_select !== expected_buffer[active_command] ||
                       dut.w_dma_buffer_size !== expected_size[active_command] ||
                       32'(dut.w_dma_buffer_offset) !== buffer_beats*monitor_bytes ||
                       dut.w_dma_read_data !== monitor_data)
                        $fatal(1,"Command %0d buffer beat %0d: select=%0d size=%0d offset=%0d/%0d data=%h/%h",
                            active_command,buffer_beats,dut.w_dma_buffer_select,dut.w_dma_buffer_size,
                            dut.w_dma_buffer_offset,buffer_beats*monitor_bytes,dut.w_dma_read_data,monitor_data);
                    buffer_beats++;
                end
                if(dut.w_dma_write_valid && dut.w_dma_write_ready) begin
                    if(!command_active || !expected_write[active_command])
                        $fatal(1,"Unexpected C-buffer source handshake");
                    if(c_source_beats>=expected_count[active_command]*expected_rows[active_command])
                        $fatal(1,"Extra C-buffer source handshake");
                    monitor_bytes=32'd1<<expected_size[active_command];
                    monitor_row=c_source_beats/expected_count[active_command];
                    monitor_beat=c_source_beats%expected_count[active_command];
                    monitor_address=expected_address[active_command]+
                        56'(monitor_row)*expected_stride[active_command]+56'(monitor_beat*monitor_bytes);
                    monitor_data=64'd0;
                    for(int byte_index=0;byte_index<8;byte_index++) begin
                        if(32'(byte_index)<monitor_bytes)
                            monitor_data[byte_index*8 +: 8]=
                                matrix_byte(2'd2,32'(monitor_address-c_base)+32'(byte_index));
                    end
                    if(dut.w_dma_buffer_select!==2'd2 ||
                        dut.w_dma_buffer_size!==expected_size[active_command] ||
                        32'(dut.w_dma_buffer_offset)!==c_source_beats*monitor_bytes ||
                        dut.w_dma_write_data!==monitor_data)
                        $fatal(1,"C source beat %0d: select=%0d size=%0d offset=%0d/%0d data=%h/%h",
                            c_source_beats,dut.w_dma_buffer_select,dut.w_dma_buffer_size,
                            dut.w_dma_buffer_offset,c_source_beats*monitor_bytes,dut.w_dma_write_data,monitor_data);
                    c_source_beats++;
                end
                // Each BT command corresponds to exactly one compute chunk.
                // Derive A offsets from the expected schedule, not DUT counters.
                if(feed_armed) begin
                    if(!feed_active && (dut.w_a_buf_lane_enable[0]===1'b1)) feed_active=1;
                    if(feed_active) begin
                        if(dut.w_a_buf_operand_type!==case_at) $fatal(1,"Wrong captured A type during feed");
                        for(int lane=0;lane<8;lane++) begin
                            expected_local_k=0;expected_lane_enable=0;expected_lane_offset=0;
                            if(feed_cycle>=32'(lane)) expected_local_k=feed_cycle-32'(lane);
                            expected_lane_enable=(32'(lane)<feed_rows)&&(feed_cycle>=32'(lane))&&
                                (expected_local_k<feed_depth);
                            if(expected_lane_enable) begin
                                if(feed_reuse)
                                    expected_lane_offset=(32'(lane)*case_k+feed_k_start+expected_local_k)*a_bytes;
                                else
                                    expected_lane_offset=(32'(lane)*feed_depth+expected_local_k)*a_bytes;
                            end
                            if(dut.w_a_buf_lane_enable[lane]!==expected_lane_enable ||
                                32'(dut.w_a_buf_lane_offset[lane])!==expected_lane_offset ||
                                dut.w_a_left_valid[lane]!==expected_lane_enable)
                                $fatal(1,"A feed: row_origin=%0d K_start=%0d cycle=%0d lane=%0d reuse=%b enable=%b/%b offset=%0d/%0d",
                                    tracked_a_row,feed_k_start,feed_cycle,lane,feed_reuse,
                                    dut.w_a_buf_lane_enable[lane],expected_lane_enable,
                                    dut.w_a_buf_lane_offset[lane],expected_lane_offset);
                            if(expected_lane_enable &&
                                32'(dut.w_a_left[lane])!==a_value(tracked_a_row+32'(lane),feed_k_start+expected_local_k))
                                $fatal(1,"A retained-buffer value mismatch at row=%0d K=%0d",
                                    tracked_a_row+32'(lane),feed_k_start+expected_local_k);
                        end
                        feed_cycle++;
                        if(feed_cycle==feed_total) begin feed_armed=0;feed_active=0;end
                    end
                end
                if((o_done || o_error) && (dut.w_dma_busy || arbiter.data_pending))
                    $fatal(1,"XTILE completed before final DMA transaction completed");
            end
        end
    end

    task automatic wait_completion(input string name, input logic expect_error);
        logic finished;
        finished=0;
        for(int cycle=0;cycle<WAIT_LIMIT;cycle++) begin
            tick();
            if(o_done || o_error) begin
                if(o_done && o_error) $fatal(1,"Done/error asserted together");
                if(o_error !== expect_error) $fatal(1,"%s: unexpected completion status",name);
                finished=1; break;
            end
        end
        if(!finished) begin
            $display("TIMEOUT controller=%s DMA=%s owner=%b HTRANS=%b HREADY=%b",
                dut.u_controller.r_state.name(),dut.u_dma.r_state.name(),
                arbiter.owner,HTRANS,HREADY);
            $display("commands=%0d reads=%0d writes=%0d captures=%0d",dma_commands,dma_reads,dma_writes,captures);
            $fatal(1,"%s timed out",name);
        end
        tick();
        if(o_busy || o_done || o_error) $fatal(1,"Status did not return to idle");
        check_active_command_complete();
        if(checked_commands != expected_commands)
            $fatal(1,"Missing commands: got=%0d expected=%0d",checked_commands,expected_commands);
        if(feed_armed || feed_active) $fatal(1,"Completion before expected feed finished");
        checking=0; command_active=0;
        repeat(2) tick();
    endtask

    function automatic logic supported(
        input logic [31:0] m,n,k,tr,tc,
        input logic at,bt
    );
        logic [63:0] r,c,d,limit,span;
        r=64'((m<tr)?m:tr); c=64'((n<tc)?n:tc);
        d=64'((k<32'(CHUNK_K))?k:32'(CHUNK_K));
        limit=64'd1<<COUNT_WIDTH; span=64'd1<<BUFFER_ADDR_WIDTH;
        return INPUT_WIDTH>=8 && ACC_WIDTH>=32 &&
            (!(at||bt)||(INPUT_WIDTH>=32 && ACC_WIDTH>=64)) &&
            r<limit && c<limit && d<limit &&
            r*d*(at?64'd4:64'd1)<=64'(INPUT_BUFFER_BYTES) &&
            c*d*(bt?64'd4:64'd1)<=64'(WEIGHT_BUFFER_BYTES) &&
            r*c*((at||bt)?64'd8:64'd4)<=64'(OUTPUT_BUFFER_BYTES) &&
            r*d*(at?64'd4:64'd1)<=span && c*d*(bt?64'd4:64'd1)<=span &&
            r*c*((at||bt)?64'd8:64'd4)<=span;
    endfunction

    task automatic run_case(
        input string name,
        input logic [31:0] m,n,k,tr,tc,
        input logic at,bt,
        input logic signed [31:0] azp,bzp,
        input logic [31:0] pattern=0,
        input logic [1:0] expect_kind=0, // 0=success, 1=precheck rejection, 2=arithmetic fault
        input logic mutate_inputs=0,
        input logic [31:0] a_skew=0,
        input logic [31:0] bt_skew=0,
        input logic [31:0] c_skew=0
    );
        logic reject,arithmetic_fault,found_fault,strip_queued,reuse_this_row;
        logic [31:0] want_reads,want_writes,want_commands,want_captures,want_clears;
        logic [31:0] nr,nc,tile_fault_k,this_fault_k,loaded_depth,chunk_count,depth;
        if(o_busy) $fatal(1,"Previous run still busy");
        case_m=m;case_n=n;case_k=k;case_tr=tr;case_tc=tc;
        case_at=at;case_bt=bt;case_azp=azp;case_bzp=bzp;case_pattern=pattern;
        a_bytes=at?4:1;bt_bytes=bt?4:1;c_bytes=(at||bt)?8:4;
        a_base=RAM_BASE+56'h100+56'(a_skew);
        bt_base=RAM_BASE+56'h20000+56'(bt_skew);c_base=RAM_BASE+56'h40000+56'(c_skew);
        reject=!supported(m,n,k,tr,tc,at,bt) ||
               (!at && (azp < -32'sd128 || azp > 32'sd127)) ||
               (!bt && (bzp < -32'sd128 || bzp > 32'sd127));
        want_reads=0;want_writes=0;want_commands=0;want_captures=0;want_clears=0;
        completed_tiles=0;found_fault=0;
        expected_commands=0;baseline_reads=0;baseline_writes=0;
        if(!reject) begin
            for(int r=0;r<32'(m);r+=32'(tr)) begin
                nr=((m-32'(r))<tr)?m-32'(r):tr;
                strip_queued=0;reuse_this_row=reference_a_reuse(nr);
                for(int c=0;c<32'(n);c+=32'(tc)) begin
                    nc=((n-32'(c))<tc)?n-32'(c):tc;
                    if(!found_fault) begin
                        tile_fault_k=32'hffff_ffff;
                        for(int rr=0;rr<32'(nr);rr++) begin
                            for(int cc=0;cc<32'(nc);cc++) begin
                                this_fault_k=fault_k(32'(r+rr),32'(c+cc));
                                if(this_fault_k<tile_fault_k) tile_fault_k=this_fault_k;
                            end
                        end
                        want_clears++;
                        if(tile_fault_k!=32'hffff_ffff) begin
                            found_fault=1;
                            chunk_count=tile_fault_k/32'(CHUNK_K)+32'd1;
                            loaded_depth=chunk_count*32'(CHUNK_K);
                            if(loaded_depth>k) loaded_depth=k;

                        end else begin
                            loaded_depth=k;
                            want_captures++;completed_tiles++;
                        end
                        if(reuse_this_row && !strip_queued) begin
                            queue_operand_load(a_base+56'(r)*56'(k)*56'(a_bytes),
                                a_bytes,k,nr,2'd0,56'(k)*56'(a_bytes));
                            strip_queued=1;
                        end
                        for(int start_k=0;start_k<32'(loaded_depth);start_k+=CHUNK_K) begin
                            depth=((k-32'(start_k))<32'(CHUNK_K))?k-32'(start_k):32'(CHUNK_K);
                            if(!reuse_this_row)
                                queue_operand_load(a_base+(56'(r)*56'(k)+56'(start_k))*56'(a_bytes),
                                    a_bytes,depth,nr,2'd0,56'(k)*56'(a_bytes));
                            queue_operand_load(bt_base+(56'(c)*56'(k)+56'(start_k))*56'(bt_bytes),
                                bt_bytes,depth,nc,2'd1,56'(k*bt_bytes));
                        end
                        if(tile_fault_k==32'hffff_ffff)
                            queue_c_store(c_base+(56'(r)*56'(n)+56'(c))*56'(c_bytes),
                                c_bytes,nc,nr,56'(n)*56'(c_bytes));
                    end
                end
            end
        end
        want_commands=expected_commands;
        for(int cmd_index=0;cmd_index<32'(expected_commands);cmd_index++) begin
            if(!expected_write[cmd_index])
                want_reads+=expected_count[cmd_index]*expected_rows[cmd_index];
            else
                want_writes+=expected_count[cmd_index]*expected_rows[cmd_index];
        end
        arithmetic_fault=!reject && found_fault;
        if((expect_kind==0 && (reject||arithmetic_fault)) ||
           (expect_kind==1 && !reject) || (expect_kind==2 && !arithmetic_fault))
            $fatal(1,"%s: reference model did not match intended test classification",name);

        fill_region(0,a_base,m*k*a_bytes);
        fill_region(1,bt_base,n*k*bt_bytes);
        fill_region(2,c_base,m*n*c_bytes);
        write_configuration(configuration(m,n,k,tr,tc,at,bt));
        i_a_base=a_base;i_bt_base=bt_base;i_c_base=c_base;i_a_zp=azp;i_b_zp=bzp;
        dma_reads=0;dma_writes=0;dma_commands=0;
        captures=0;clears=0;wait_clocks=0;
        checked_commands=0;command_active=0;bus_beats=0;buffer_beats=0;
        packed_reads=0;native_reads=0;
        c_source_beats=0;dma_bus_pending=0;
        a_commands=0;bt_commands=0;a_reads=0;bt_reads=0;
        tracked_a_row=0;feed_armed=0;feed_active=0;feed_cycle=0;
        packed_c_writes=0;native_c_writes=0;int64_c_writes=0;checking=1;
        tick();i_start=1;tick();i_start=0;
        if(!o_busy) $fatal(1,"Start not accepted");
        if(mutate_inputs && !reject) begin
            i_a_base='1;i_bt_base='1;i_c_base='1;
            i_a_zp=32'sh7fff_ffff;i_b_zp=32'sh8000_0000;
            write_configuration(64'd0);
            i_start=1;tick();i_start=0;
        end
        wait_completion(name,reject||arithmetic_fault);
        if(dma_reads!=want_reads || dma_writes!=want_writes || dma_commands!=want_commands ||
           captures!=want_captures || clears!=want_clears)
            $fatal(1,"%s counts: reads=%0d/%0d writes=%0d/%0d commands=%0d/%0d captures=%0d/%0d clears=%0d/%0d",
                name,dma_reads,want_reads,dma_writes,want_writes,dma_commands,want_commands,
                captures,want_captures,clears,want_clears);
        // Includes C sentinels for the faulting/later tiles and guards around all matrices.
        check_region(2,c_base,m*n*c_bytes);
        check_region(0,a_base,m*k*a_bytes);
        check_region(1,bt_base,n*k*bt_bytes);
        tests++;
        $display("PASS: %s (%s), commands=%0d reads=%0d (packed64=%0d native=%0d same_schedule_elements=%0d) writes=%0d tiles=%0d waits=%0d",
            name,reject?"rejected":(arithmetic_fault?"overflow":"C verified"),dma_commands,dma_reads,
            packed_reads,native_reads,baseline_reads,dma_writes,completed_tiles,wait_clocks);
        $display("      C stores: packed_INT32=%0d native_INT32=%0d INT64=%0d baseline_elements=%0d",
            packed_c_writes,native_c_writes,int64_c_writes,baseline_writes);
        $display("      A commands=%0d A reads=%0d; BT commands=%0d BT reads=%0d; A capacity=%0d",
            a_commands,a_reads,bt_commands,bt_reads,INPUT_BUFFER_BYTES);
    endtask

    initial begin
        if(INPUT_WIDTH!=32 || ACC_WIDTH!=64 || CHUNK_K!=8 || COUNT_WIDTH<4 || COUNT_WIDTH>32 ||
           BUFFER_ADDR_WIDTH<1 || BUFFER_ADDR_WIDTH>32)
            $fatal(1,"Run this suite with raw INPUT_WIDTH=32, ACC_WIDTH=64 and valid chunk/count/offset widths");
        repeat(4) @(posedge clk);#2;rst_n=1;repeat(2) tick();

        run_case("zero-ZP classic regression",2,2,2,2,2,0,0,0,0,1);
        run_case("INT8 A zero point -17",3,5,9,3,5,0,0,-17,0);
        run_case("INT8 both zero points",3,5,9,3,5,0,0,-17,23);
        run_case("INT8 extremes produce 9-bit centered values",2,3,5,2,3,0,0,-128,127,2);
        run_case("INT8 extremes across 3 K chunks",8,8,20,8,8,0,0,-128,127,2);
        run_case("nonzero ZP across 4 output tiles",12,10,20,8,8,0,0,-17,23);
        run_case("INT8 K=512",8,8,512,8,8,0,0,-17,23);
        run_case("INT32 x INT8 nonzero ZP",3,2,9,3,2,1,0,123456,-17);
        run_case("INT8 x INT32 nonzero ZP",5,3,17,4,2,0,1,19,-987654);
        run_case("INT32 x INT32 nonzero ZP",4,5,10,3,4,1,1,10000,-20000);
        run_case("positive 33-bit centered operand",1,1,9,1,1,1,0,32'sh8000_0000,-128,8);
        run_case("negative product with 33-bit operand",1,1,9,1,1,0,1,127,32'sh8000_0000,9);
        run_case("INT32 minimum product fits INT64",1,1,1,1,1,1,1,0,0,3);
        run_case("negative partial sum close to INT64 minimum",1,1,2,1,1,1,1,0,0,12);
        run_case("captured ZP/config/bases and busy-start ignored",3,3,9,2,2,0,0,-17,23,0,0,1);
        run_case("reject A INT8 ZP -129",1,1,1,1,1,0,0,-129,0,0,1);
        run_case("reject A INT8 ZP +128",1,1,1,1,1,0,0,128,0,0,1);
        run_case("reject BT INT8 ZP -129",1,1,1,1,1,0,0,0,-129,0,1);
        run_case("reject BT INT8 ZP +128",1,1,1,1,1,0,0,0,128,0,1);
        run_case("success after range rejections",2,2,2,2,2,0,0,-17,23,1);
        run_case("positive product overflow",1,1,1,1,1,1,1,32'sh8000_0000,32'sh8000_0000,4,2);
        run_case("recovery after product overflow",2,2,2,2,2,0,0,-17,23,1);
        run_case("negative product overflow",1,1,1,1,1,1,1,32'sh8000_0000,32'sh7fff_ffff,13,2);
        run_case("positive partial-sum overflow",1,1,2,1,1,1,1,0,0,3,2);
        run_case("negative partial-sum overflow",1,1,3,1,1,1,1,0,0,12,2);
        run_case("overflow before later mathematical cancellation",1,1,4,1,1,1,1,0,0,5,2);
        run_case("overflow on last contribution of first chunk",1,1,9,1,1,1,1,0,0,10,2);
        run_case("partial-sum overflow across chunk boundary",1,1,9,1,1,1,1,0,0,11,2);
        run_case("product overflow in second K chunk",2,3,20,2,3,1,1,32'sh8000_0000,32'sh8000_0000,7,2);
        run_case("early overflow while 8x8 wavefront is active",8,8,20,8,8,1,1,32'sh8000_0000,32'sh8000_0000,4,2);
        run_case("8x8 recovery after active-wavefront fault",8,8,20,8,8,0,0,-17,23);
        run_case("earlier tile retained; faulting tile untouched",1,2,1,1,1,1,1,32'sh8000_0000,32'sh8000_0000,6,2);
        run_case("final recovery without reset",12,10,20,8,8,0,0,-17,23);
        // Explicit packing and fallback coverage. Final arguments: pattern,
        // expected error kind, mutate inputs, A-base skew, BT-base skew.
        run_case("packed INT8 aligned 8x8",8,8,8,8,8,0,0,-17,23);
        run_case("packed INT32 aligned 8x8",8,8,8,8,8,1,1,10000,-20000);
        run_case("packed mixed INT32 x INT8",3,5,16,3,5,1,0,123456,-17);
        run_case("packed mixed INT8 x INT32",3,5,16,3,5,0,1,19,-987654);
        run_case("INT8 single-row ignores unaligned stride",1,1,9,1,1,0,0,-17,23);
        run_case("A packs while multirow BT falls back",1,3,9,1,3,0,0,-17,23);
        run_case("BT packs while multirow A falls back",3,1,9,3,1,0,0,-17,23);
        run_case("INT8 stride-12 fallback including short tail",2,3,12,2,3,0,0,-17,23);
        run_case("INT32 stride-36 fallback",2,3,9,2,3,1,1,10000,-20000);
        run_case("INT8 A base offset one",2,3,8,2,3,0,0,-17,23,0,0,0,1,0);
        run_case("INT8 BT base offset seven",2,3,8,2,3,0,0,-17,23,0,0,0,0,7);
        run_case("INT32 A base aligned four but not eight",2,3,8,2,3,1,1,10000,-20000,0,0,0,4,0);
        run_case("INT32 BT base aligned four but not eight",2,3,8,2,3,1,1,10000,-20000,0,0,0,0,4);
        run_case("packed K=128 with boundary output tiles",9,10,128,8,8,0,0,-17,23);
        run_case("C packed aligned 2x4",2,4,8,2,4,0,0,-17,23);
        run_case("C odd active columns fallback",2,3,8,2,3,0,0,-17,23);
        run_case("C odd N stride rejects multirow packing",2,9,8,2,4,0,0,-17,23);
        run_case("C single row ignores unused odd stride",1,3,8,1,2,0,0,-17,23);
        run_case("C base aligned four but not eight",2,4,8,2,4,0,0,-17,23,0,0,0,0,0,4);
        run_case("C even boundary column remainder packs",3,6,8,3,4,0,0,-17,23);
        run_case("C odd requested tile width with even remainder",2,8,8,2,3,0,0,-17,23);
        run_case("C two-column tile at base plus four falls back",2,2,8,2,2,0,0,-17,23,0,0,0,0,0,4);
        run_case("C INT64 remains one element per transfer",2,2,8,2,2,1,0,123456,-17);
        run_case("A reuse Q-projection 32x128 K128",32,128,128,8,8,0,0,-17,23);
        run_case("A exact 4096-byte strip INT8 K512",8,16,512,8,8,0,0,-17,23);
        run_case("A exact 4096-byte strip INT32 K128",8,16,128,8,8,1,0,123456,-17);
        run_case("A capacity fallback INT32 K512",8,16,512,8,8,1,0,123456,-17);
        run_case("A fallback then clipped-row reuse K129",9,10,129,8,8,1,0,123456,-17);
        run_case("A unaligned INT8 base full native strip",9,10,128,8,8,0,0,-17,23,0,0,0,1,0);
        run_case("A four-byte-aligned INT32 full native strip",9,10,128,8,8,1,0,123456,-17,0,0,0,4,0);
        run_case("A consecutive-run shape baseline",3,17,17,3,8,0,0,-17,23);
        run_case("A consecutive-run shape changed data",3,17,17,3,8,0,0,-128,127,2);
        run_case("A arithmetic overflow in reused later C column",8,16,20,8,8,1,1,32'sh8000_0000,32'sh8000_0000,14,2);
        run_case("A recovery after reused-column overflow",8,16,20,8,8,0,0,-17,23);
        run_case("A odd full-row stride and K tail",12,10,21,8,8,0,0,-17,23);
        $display("PASS: XTILE A-reuse/packed-I-O/zero-point/overflow integration, %0d cases; A_BYTES=%0d CHUNK_K=%0d RAM_LATENCY=%0d",tests,INPUT_BUFFER_BYTES,CHUNK_K,RAM_LATENCY);
        $finish;
    end
    initial begin #20000000; $fatal(1,"Global integration-test timeout"); end
`ifdef XTILE_TRACE_FST
    initial begin
        $dumpfile("tb_xtile_a_reuse.fst");
        $dumpvars(0,tb_xtile_a_reuse);
    end
`endif
endmodule
