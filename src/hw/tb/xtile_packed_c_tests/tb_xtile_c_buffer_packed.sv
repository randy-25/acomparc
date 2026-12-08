`timescale 1ns/1ps
module tb_xtile_c_buffer_packed;
    import cvw::*;
    parameter int BUS_WIDTH=64;
    parameter int ACC_WIDTH=64;
    localparam int ARRAY_ROWS=8, ARRAY_COLUMNS=8, BUFFER_ADDR_WIDTH=16;
    function automatic cvw_t make_params();
        cvw_t p;
        p='0;
        p.XLEN=BUS_WIDTH;p.AHBW=BUS_WIDTH;p.PA_BITS=(BUS_WIDTH==64)?56:34;
        return p;
    endfunction
    localparam cvw_t P=make_params();
    logic clk=0,rst_n=0;
    always #5 clk=~clk;
    logic i_capture=0,i_output_type=0,i_write_ready=0;
    logic [3:0] i_tile_rows=0,i_tile_columns=0;
    logic signed [ACC_WIDTH-1:0] i_c_data [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];
    logic [BUFFER_ADDR_WIDTH-1:0] i_buffer_offset=0;
    logic [2:0] i_buffer_size=2;
    wire o_write_valid;
    wire [P.AHBW-1:0] o_write_data;
    logic [63:0] snapshot [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];
    logic snapshot_valid=0,snapshot_type=0;
    logic [31:0] snapshot_rows=0,snapshot_columns=0;
    logic [31:0] checks=0,captures=0;
    xtile_c_buffer #(.P(P),.ARRAY_ROWS(ARRAY_ROWS),.ARRAY_COLUMNS(ARRAY_COLUMNS),
        .ACC_WIDTH(ACC_WIDTH),.BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),.BUFFER_BYTES(512)) dut (.*);

    task automatic tick;
        @(posedge clk);#2;
    endtask
    task automatic seed_array(input logic [31:0] seed);
        logic [31:0] low_word,high_word,index;
        for(int r=0;r<ARRAY_ROWS;r++) begin
            for(int c=0;c<ARRAY_COLUMNS;c++) begin
                index=32'(r)*32'd8+32'(c)+seed;
                low_word=((index&32'd1)!=0)?32'h8000_0000+index:32'h7fff_ffff-index;
                high_word=32'h1234_0000+index;
                i_c_data[r][c]=ACC_WIDTH'({high_word,low_word});
            end
        end
    endtask
    task automatic capture(input logic [3:0] rows,columns,input logic output_type);
        tick();i_capture=1;i_tile_rows=rows;i_tile_columns=columns;i_output_type=output_type;
        snapshot_rows=32'(rows);snapshot_columns=32'(columns);snapshot_type=output_type;
        snapshot_valid=(rows!=4'd0)&&(columns!=4'd0)&&(rows<=4'd8)&&(columns<=4'd8)&&
            (output_type?(ACC_WIDTH>=64):(ACC_WIDTH>=32));
        for(int r=0;r<ARRAY_ROWS;r++) begin
            for(int c=0;c<ARRAY_COLUMNS;c++) begin
                if(output_type) snapshot[r][c]=64'(i_c_data[r][c]);
                else snapshot[r][c]={32'd0,32'(i_c_data[r][c])};
            end
        end
        tick();i_capture=0;captures++;
    endtask
    task automatic check_current(input logic want_valid,input logic [63:0] want_data);
        if(o_write_valid!==want_valid || 64'(o_write_data)!==want_data)
            $fatal(1,"BUS=%0d ACC=%0d rows=%0d cols=%0d type=%b offset=%0d size=%0d valid=%b/%b data=%h/%h",
                BUS_WIDTH,ACC_WIDTH,snapshot_rows,snapshot_columns,snapshot_type,i_buffer_offset,
                i_buffer_size,o_write_valid,want_valid,o_write_data,want_data);
        checks++;
    endtask
    task automatic probe(input logic [31:0] offset,input logic [2:0] size,
                         input logic [31:0] stalls=0);
        logic want_valid;
        logic [31:0] element,row,column,element_bytes;
        logic [63:0] want_data;
        want_valid=0;want_data=0;
        element_bytes=snapshot_type?32'd8:32'd4;
        element=offset/element_bytes;row=0;column=0;
        if(snapshot_columns!=0) begin
            row=element/snapshot_columns;column=element%snapshot_columns;
        end
        if(rst_n && snapshot_valid && row<snapshot_rows && column<snapshot_columns) begin
            if(snapshot_type) begin
                want_valid=(BUS_WIDTH>=64)&&(size==3)&&(offset%8==0);
                if(want_valid) want_data=snapshot[row][column];
            end else if(size==2) begin
                want_valid=(BUS_WIDTH>=32)&&(offset%4==0);
                if(want_valid) want_data=snapshot[row][column];
            end else if(size==3) begin
                want_valid=(BUS_WIDTH>=64)&&(offset%8==0)&&(column+1<snapshot_columns);
                if(want_valid) want_data={32'(snapshot[row][column+1]),32'(snapshot[row][column])};
            end
        end
        tick();i_buffer_offset=BUFFER_ADDR_WIDTH'(offset);i_buffer_size=size;i_write_ready=0;
        #1;check_current(want_valid,want_data);
        for(int wait_cycle=0;wait_cycle<32'(stalls);wait_cycle++) begin
            tick();check_current(want_valid,want_data);
        end
        i_write_ready=1;tick();check_current(want_valid,want_data);i_write_ready=0;
    endtask

    initial begin
        if((BUS_WIDTH!=32 && BUS_WIDTH!=64)||(ACC_WIDTH!=32 && ACC_WIDTH!=64))
            $fatal(1,"Unit test supports 32/64-bit bus and accumulator widths");
        seed_array(0);repeat(3) tick();check_current(0,0);rst_n=1;
        probe(0,2);probe(0,3);
        // Every actual tile shape. Distinct signed low words and high words
        // expose element swaps, sign-extension mistakes, and stale data.
        for(int rows=1;rows<=8;rows++) begin
            for(int columns=1;columns<=8;columns++) begin
                seed_array(32'(rows)*32'd31+32'(columns));
                capture(4'(rows),4'(columns),0);
                // Live array/configuration changes must not affect snapshot.
                seed_array(32'd1000);i_tile_rows=0;i_tile_columns=0;i_output_type=1;
                probe(0,3,3);
                for(int offset=0;offset<=rows*columns*4+8;offset++) begin
                    probe(32'(offset),2);probe(32'(offset),3);
                end
                probe(0,0);probe(0,1);probe(0,4);probe(65528,3);probe(65532,2);
            end
        end
        $display("PASS: all 64 INT32 tile shapes, packed/native reads, alignment, row boundaries, snapshots and stalls");
        // Explicit cross-row boundary: offset 8 is the last INT32 of row 0.
        // A pair must not include row 1 column 0, even though both bytes exist.
        seed_array(0);capture(2,3,0);probe(8,3,3);probe(16,3,3);
        // Repeated reads/handshakes do not consume the captured elements.
        probe(0,3);probe(0,3);
        // INT64 follows its original one-element-per-transfer behavior.
        seed_array(32'd4000);
        i_c_data[0][0]=ACC_WIDTH'(64'h8000_0000_0000_0000);
        i_c_data[0][1]=ACC_WIDTH'(64'hffff_ffff_ffff_ffff);
        i_c_data[0][2]=ACC_WIDTH'(64'h7fff_ffff_ffff_ffff);
        capture(8,8,1);
        for(int offset=0;offset<=520;offset++) begin
            probe(32'(offset),3);probe(32'(offset),2);
        end
        probe(0,3,3);probe(65528,3);
        $display("PASS: INT64 behavior / unsupported-width rejection");
        // Invalid captures invalidate prior data; recovery requires no reset.
        capture(0,1,0);probe(0,2);probe(0,3);
        capture(1,0,0);probe(0,2);probe(0,3);
        capture(9,1,0);probe(0,2);probe(0,3);
        capture(1,9,0);probe(0,2);probe(0,3);
        seed_array(32'd5000);capture(1,1,0);probe(0,2);probe(0,3);
        tick();rst_n=0;snapshot_valid=0;#1;check_current(0,0);
        tick();rst_n=1;probe(0,2);probe(0,3);
        $display("PASS: packed C-buffer BUS_WIDTH=%0d ACC_WIDTH=%0d captures=%0d checks=%0d",
            BUS_WIDTH,ACC_WIDTH,captures,checks);
        $finish;
    end
    initial begin #2000000;$fatal(1,"Packed C-buffer unit-test timeout");end
`ifdef XTILE_TRACE_FST
    initial begin $dumpfile("tb_xtile_c_buffer_packed.fst");$dumpvars(0,tb_xtile_c_buffer_packed);end
`endif
endmodule
