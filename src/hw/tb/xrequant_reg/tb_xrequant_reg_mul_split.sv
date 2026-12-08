`timescale 1ns/1ps
module tb_xrequant_reg_mul_split;
    logic clk=1'b0;
    always #5 clk=~clk;
    logic signed [63:0] a,b;
    logic signed [96:0] low,low_q;
    logic signed [95:0] high,high_q;
    logic signed [127:0] product,expected;
    integer fd,fields,checks=0;
    string path;
    xrequant_reg_mul_partials u_partial (.i_operand(a),.i_multiplier(b),.o_low(low),.o_high(high));
    always_ff @(posedge clk) begin low_q<=low; high_q<=high; end
    xrequant_reg_mul_merge u_merge (.i_low(low_q),.i_high(high_q),.o_product(product));
    initial begin
        path="mul2_vectors.hex";
        if ($value$plusargs("MUL_VECTORS=%s",path)) begin end
        fd=$fopen(path,"r"); if (fd==0) $fatal(1,"Cannot open multiplication vectors");
        while (!$feof(fd)) begin
            @(negedge clk);
            fields=$fscanf(fd,"%h %h %h\n",a,b,expected);
            if (fields==3) begin
                @(posedge clk); #1;
                if (product !== expected) $fatal(1,"Exact product mismatch %h * %h = %h, expected %h",a,b,product,expected);
                checks++;
            end else if (fields!=-1) $fatal(1,"Malformed vector");
        end
        $fclose(fd);
        if (checks!=10196) $fatal(1,"Incomplete product suite");
        $display("PASS: split signed multiplication, %0d independent exact 128-bit products",checks);
        $finish;
    end
endmodule
