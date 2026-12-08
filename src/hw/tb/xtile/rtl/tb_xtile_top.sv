`timescale 1ns/1ps

// Actual xtile_top + actual arbiter + actual CV-Wally ram_ahb.
// The testbench CPU-port driver initializes/checks RAM; no CPU core is modeled.
module tb_xtile_top;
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

    logic checking = 0, classic_matrix = 0, extreme_values = 0;
    logic case_at = 0, case_bt = 0;
    logic [31:0] case_m, case_n, case_k, a_bytes, bt_bytes, c_bytes;
    logic [55:0] a_base, bt_base, c_base;
    logic unsigned [31:0] dma_reads = 0, dma_writes = 0, dma_commands = 0;
    logic unsigned [31:0] captures = 0, clears = 0, wait_clocks = 0, tests = 0;

    function automatic logic signed [31:0] a_value(input logic [31:0] r,k);
        logic signed [31:0] v;
        if (extreme_values) return 32'sh8000_0000;
        if (classic_matrix) return $signed(r*32'd2+k+32'd1);
        v = $signed((r*32'd7+k*32'd3)%32'd17)-32'sd8;
        return case_at ? v*32'sd65537 : v;
    endfunction
    function automatic logic signed [31:0] bt_value(input logic [31:0] c,k);
        logic signed [31:0] v;
        if (extreme_values) return 32'sh8000_0000;
        if (classic_matrix) return $signed(32'd5+k*32'd2+c);
        v = $signed((c*32'd5+k*32'd2)%32'd19)-32'sd9;
        return case_bt ? v*32'sd257 : v;
    endfunction
    function automatic logic signed [63:0] golden_c(input logic [31:0] r,c);
        logic signed [63:0] sum;
        sum = 0;
        for (int k=0;k<32'(case_k);k++)
            sum += 64'(a_value(r,32'(k))) * 64'(bt_value(c,32'(k)));
        return sum;
    endfunction

    // Byte expected at a packed matrix offset: kind 0=A, 1=BT, 2=C.
    function automatic logic [7:0] matrix_byte(
        input logic [1:0] kind,
        input logic [31:0] offset
    );
        logic [31:0] width_bytes, element, within_element;
        logic [63:0] value;
        width_bytes = kind==0 ? a_bytes : (kind==1 ? bt_bytes : c_bytes);
        element = offset/width_bytes;
        within_element = offset%width_bytes;
        case(kind)
            0: value = 64'(a_value(element/case_k,element%case_k));
            1: value = 64'(bt_value(element/case_k,element%case_k));
            default: value = golden_c(element/case_n,element%case_n);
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
        if(cpu_HRESP !== 0) $fatal(1,"CPU-port RAM write error");
        #2; cpu_HWSTRB=0;
    endtask
    task automatic cpu_read64(input logic [55:0] address, output logic [63:0] data);
        cpu_HADDR=address; cpu_HWRITE=0; cpu_HSIZE=3; cpu_HTRANS=2'b10;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        #2; cpu_HTRANS=0;
        do @(posedge clk); while(cpu_HREADY !== 1'b1);
        if(cpu_HRESP !== 0) $fatal(1,"CPU-port RAM read error");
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
                if(dut.w_xtile_arr_clear_acc) clears++;
                if(arbiter.owner && HREADY && HTRANS[1]) begin
                    if(HTRANS !== 2'b10 || HBURST !== 0 || HMASTLOCK !== 0)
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
                if(o_done && (dut.w_dma_busy || arbiter.data_pending))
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
        input logic [1:0] pattern=0, // 1=classic; 2=INT32 minimum operands
        input logic unaligned_int8=0,
        input logic mutate_inputs=0,
        input logic force_error=0,
        input logic misalign_c=0
    );
        logic reject;
        logic [31:0] want_reads,want_commands,want_tiles,nr,nc,depths;
        if(o_busy) $fatal(1,"Previous run still busy");
        case_m=m; case_n=n; case_k=k; case_at=at; case_bt=bt;
        classic_matrix=(pattern==1); extreme_values=(pattern==2);
        a_bytes=at?4:1; bt_bytes=bt?4:1; c_bytes=(at||bt)?8:4;
        a_base=RAM_BASE+56'h100+(unaligned_int8?56'd1:56'd0);
        bt_base=RAM_BASE+56'h6000+(unaligned_int8?56'd3:56'd0);
        c_base=RAM_BASE+56'hc000+(misalign_c?56'd1:56'd0);
        reject=force_error || !supported(m,n,k,tr,tc,at,bt);

        fill_region(0,a_base,m*k*a_bytes);
        fill_region(1,bt_base,n*k*bt_bytes);
        fill_region(2,c_base,m*n*c_bytes);
        write_configuration(configuration(m,n,k,tr,tc,at,bt));
        i_a_base=a_base; i_bt_base=bt_base; i_c_base=c_base;
        dma_reads=0; dma_writes=0; dma_commands=0;
        captures=0; clears=0; wait_clocks=0; checking=1;
        tick(); i_start=1;
        tick(); i_start=0;
        if(!o_busy) $fatal(1,"Start not accepted");
        if(mutate_inputs && !reject) begin
            // Controller must use its accepted snapshot throughout the run.
            i_a_base='1; i_bt_base='1; i_c_base='1;
            write_configuration(64'd0);
            i_start=1; tick(); i_start=0; // Must be ignored while busy.
        end
        wait_completion(name,reject);

        if(reject) begin
            if(dma_commands!=0 || dma_reads!=0 || dma_writes!=0 || captures!=0 || clears!=0)
                $fatal(1,"Rejected run caused memory/compute side effects");
        end else begin
            want_reads=0; want_commands=0; want_tiles=0;
            depths=(k+32'(CHUNK_K)-1)/32'(CHUNK_K);
            for(int r=0;r<32'(m);r+=32'(tr)) begin
                nr=((m-32'(r))<tr)?m-32'(r):tr;
                for(int c=0;c<32'(n);c+=32'(tc)) begin
                    nc=((n-32'(c))<tc)?n-32'(c):tc;
                    want_reads+=(nr+nc)*k;
                    want_commands+=2*depths+1; want_tiles++;
                end
            end
            if(dma_reads!=want_reads || dma_writes!=m*n || dma_commands!=want_commands ||
               captures!=want_tiles || clears!=want_tiles)
                $fatal(1,"%s count mismatch: reads=%0d/%0d writes=%0d/%0d commands=%0d/%0d captures=%0d/%0d clears=%0d/%0d",
                    name,dma_reads,want_reads,dma_writes,m*n,dma_commands,want_commands,
                    captures,want_tiles,clears,want_tiles);
            check_region(2,c_base,m*n*c_bytes);
            check_region(0,a_base,m*k*a_bytes);
            check_region(1,bt_base,n*k*bt_bytes);
        end
        tests++;
        $display("PASS: %s (%s), DMA commands=%0d reads=%0d writes=%0d captures=%0d RAM_waits=%0d",
            name,reject?"rejected":"C verified",dma_commands,dma_reads,dma_writes,captures,wait_clocks);
    endtask

    initial begin
        if(CHUNK_K<1 || COUNT_WIDTH<1 || COUNT_WIDTH>32 || BUFFER_ADDR_WIDTH<1 || BUFFER_ADDR_WIDTH>32)
            $fatal(1,"Unsupported test parameter profile");
        repeat(4) @(posedge clk);
        #2; rst_n=1;
        repeat(2) tick();

        // Before any cfg_we: cfg_written must have reset to zero.
        checking=1; tick(); i_start=1; tick(); i_start=0;
        wait_completion("configuration not written",1);
        if(dma_commands!=0 || dma_reads!=0 || dma_writes!=0) $fatal(1,"Unwritten config accessed RAM");
        tests++; $display("PASS: configuration not written");

        run_case("classic 2x2 C=[19,22;43,50]",2,2,2,2,2,0,0,1);
        run_case("1x1 K=1",1,1,1,1,1,0,0);
        run_case("rectangular 2x3 K=5",2,3,5,2,3,0,0);
        run_case("12x10 K=20, tiles and K remainders",12,10,20,8,8,0,0);
        run_case("3x5 K=9, clipped active dimensions",3,5,9,8,8,0,0);
        run_case("8x8 K=512, 64 K chunks",8,8,512,8,8,0,0);
        run_case("INT32 x INT8",3,2,9,3,2,1,0);
        run_case("INT8 x INT32",5,3,17,4,2,0,1);
        run_case("INT32 x INT32",4,5,10,3,4,1,1);
        run_case("INT32 minimum times minimum",1,1,1,1,1,1,1,2);
        run_case("INT8 unaligned bases, all byte lanes",3,5,9,3,5,0,0,0,1);
        run_case("config/base snapshot and busy-start ignored",3,3,9,2,2,0,0,0,0,1);
        run_case("zero K rejected",2,2,0,2,2,0,0,0,0,0,1);
        run_case("misaligned C rejected",2,2,2,2,2,0,0,0,0,0,1,1);
        run_case("success after rejected commands",2,2,2,2,2,0,0,1);
        $display("PASS: xtile_top integration, %0d cases, PE=%0d ACC=%0d CHUNK_K=%0d RAM_LATENCY=%0d",
            tests,INPUT_WIDTH,ACC_WIDTH,CHUNK_K,RAM_LATENCY);
        $finish;
    end
    initial begin #20000000; $fatal(1,"Global integration-test timeout"); end
`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_top.fst");
        $dumpvars(0,tb_xtile_top);
    end
`endif
endmodule
