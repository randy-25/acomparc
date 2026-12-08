`timescale 1ns/1ps

// Actual xtile_top + actual arbiter + actual CV-Wally ram_ahb.
// The testbench CPU-port driver initializes/checks RAM; no CPU core is modeled.
module tb_xtile_zero_point;
    import cvw::*;
    parameter int INPUT_WIDTH = 32;
    parameter int ACC_WIDTH = 64;
    parameter int CHUNK_K = 8;
    parameter int COUNT_WIDTH = 16;
    parameter int BUFFER_ADDR_WIDTH = 16;
    parameter int INPUT_BUFFER_BYTES = 8 * CHUNK_K * 4;
    parameter int WEIGHT_BUFFER_BYTES = 8 * CHUNK_K * 4;
    parameter int OUTPUT_BUFFER_BYTES = 512;
    parameter int RAM_LATENCY = 2;

    localparam int RAM_BYTES = 65536;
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

    localparam logic signed [127:0] I64_MIN = -128'sd9223372036854775808;
    localparam logic signed [127:0] I64_MAX =  128'sd9223372036854775807;

    function automatic logic signed [31:0] a_value(input logic [31:0] r,k);
        logic signed [31:0] v;
        case (case_pattern)
            1: return $signed(r*32'd2+k+32'd1);
            2: return (((r+k)&32'd1) != 32'd0) ? -32'sd128 : 32'sd127;
            3,5,12: return 32'sh8000_0000;
            4,6,7,8,11,13: return 32'sh7fff_ffff;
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

    // Check actual DMA bus transfers, independently of DUT buffer internals.
    always @(posedge clk) begin
        if(rst_n) begin
            if($isunknown({o_busy,o_done,o_error,dma_HTRANS,HREADY}))
                $fatal(1,"Unknown control output after reset");
            if(HREADY && HTRANS[1] && !HSELRam)
                $fatal(1,"AHB request outside test RAM: %h",HADDR);
            if(checking) begin
                if(!HREADY) wait_clocks++;
                if(dut.w_dma_cmd_valid && dut.w_dma_cmd_ready) dma_commands++;
                if(dut.w_c_buf_capture) captures++;
                if(dut.w_xtile_arr_overflow && dut.w_c_buf_capture)
                    $fatal(1,"Overflowing tile was captured");
                if(dut.w_xtile_arr_overflow && dut.w_dma_cmd_valid && dut.w_dma_cmd_write)
                    $fatal(1,"Overflowing tile issued a C-store command");
                if(dut.w_xtile_arr_clear_acc) clears++;
                if(arbiter.owner && HREADY && HTRANS[1]) begin
                    if(HTRANS !== 2'b10 || HBURST !== 3'b000 || HMASTLOCK !== 1'b0)
                        $fatal(1,"Expected unlocked SINGLE/NONSEQ DMA transfers");
                    if(HWRITE) begin
                        if(HADDR<c_base || HADDR>=c_base+56'(case_m*case_n*c_bytes) ||
                           HSIZE !== ((case_at||case_bt)?3'd3:3'd2))
                            $fatal(1,"Unexpected DMA C write: addr=%h size=%0d",HADDR,HSIZE);
                        dma_writes++;
                    end else begin
                        if(HADDR>=a_base && HADDR<a_base+56'(case_m*case_k*a_bytes)) begin
                            if(HSIZE !== (case_at?3'd2:3'd0)) $fatal(1,"Wrong A read size");
                        end else if(HADDR>=bt_base && HADDR<bt_base+56'(case_n*case_k*bt_bytes)) begin
                            if(HSIZE !== (case_bt?3'd2:3'd0)) $fatal(1,"Wrong BT read size");
                        end else $fatal(1,"Unexpected DMA read address: %h",HADDR);
                        dma_reads++;
                    end
                end
                if((o_done || o_error) && (dut.w_dma_busy || arbiter.data_pending))
                    $fatal(1,"XTILE completed before final DMA store completed");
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
        checking=0;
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
        input logic mutate_inputs=0
    );
        logic reject,arithmetic_fault,found_fault;
        logic [31:0] want_reads,want_writes,want_commands,want_captures,want_clears;
        logic [31:0] nr,nc,depths,tile_fault_k,this_fault_k,loaded_depth,chunk_count;
        if(o_busy) $fatal(1,"Previous run still busy");
        case_m=m;case_n=n;case_k=k;case_tr=tr;case_tc=tc;
        case_at=at;case_bt=bt;case_azp=azp;case_bzp=bzp;case_pattern=pattern;
        a_bytes=at?4:1;bt_bytes=bt?4:1;c_bytes=(at||bt)?8:4;
        a_base=RAM_BASE+56'h100;bt_base=RAM_BASE+56'h6000;c_base=RAM_BASE+56'hc000;
        reject=!supported(m,n,k,tr,tc,at,bt) ||
               (!at && (azp < -32'sd128 || azp > 32'sd127)) ||
               (!bt && (bzp < -32'sd128 || bzp > 32'sd127));
        want_reads=0;want_writes=0;want_commands=0;want_captures=0;want_clears=0;
        completed_tiles=0;found_fault=0;
        depths=(k+32'(CHUNK_K)-1)/32'(CHUNK_K);
        if(!reject) begin
            for(int r=0;r<32'(m);r+=32'(tr)) begin
                nr=((m-32'(r))<tr)?m-32'(r):tr;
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
                            want_reads+=(nr+nc)*loaded_depth;
                            want_commands+=32'd2*chunk_count;
                        end else begin
                            want_reads+=(nr+nc)*k;
                            want_writes+=nr*nc;
                            want_commands+=32'd2*depths+32'd1;
                            want_captures++;completed_tiles++;
                        end
                    end
                end
            end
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
        captures=0;clears=0;wait_clocks=0;checking=1;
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
        $display("PASS: %s (%s), commands=%0d reads=%0d writes=%0d completed_tiles=%0d RAM_waits=%0d",
            name,reject?"rejected":(arithmetic_fault?"overflow":"C verified"),dma_commands,dma_reads,dma_writes,completed_tiles,wait_clocks);
    endtask

    initial begin
        if(INPUT_WIDTH!=32 || ACC_WIDTH!=64 || CHUNK_K<1 || COUNT_WIDTH<4 || COUNT_WIDTH>32 ||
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
        $display("PASS: XTILE zero-point/overflow integration, %0d cases; CHUNK_K=%0d RAM_LATENCY=%0d",tests,CHUNK_K,RAM_LATENCY);
        $finish;
    end
    initial begin #20000000; $fatal(1,"Global integration-test timeout"); end
`ifdef XTILE_TRACE_FST
    initial begin
        $dumpfile("tb_xtile_zero_point.fst");
        $dumpvars(0,tb_xtile_zero_point);
    end
`endif
endmodule
