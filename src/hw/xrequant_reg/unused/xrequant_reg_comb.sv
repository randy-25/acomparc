// Pure combinational ISA evaluation. No clock, request FSM or architectural
// writes. Callers register a result/fault and commit setup only at M completion.
module xrequant_reg_comb (
    input logic [31:0] i_insn,
    input logic [63:0] i_rs1,
    input logic [63:0] i_rs2,

    input logic i_cfg_valid, 
    input logic i_zp_valid,

    input logic [2:0] i_mode,
    input logic [5:0] i_shift,

    input logic signed [31:0] i_zin, 
    input logic signed [31:0] i_zout,

    output logic o_cfg, 
    output logic o_set_zp,
    output logic o_scalar, 
    output logic o_p2,

    output logic [4:0] o_rd,
    output logic [63:0] o_result,
    output logic o_exception,
    output logic [4:0] o_cause
);
    logic illegal;
    logic arithmetic_error;

    logic signed [63:0] operand0, operand1, multiplier;
    
    logic signed [127:0] product0, product1;

    logic [63:0] result;
    
    xrequant_reg_front u_front (.*,
        .o_illegal(illegal));
    xrequant_reg_multiply u_mul0 (.i_operand(operand0), .i_multiplier(multiplier),
        .i_bypass(i_mode == 3'd0), .o_product(product0));
    xrequant_reg_multiply u_mul1 (.i_operand(operand1), .i_multiplier(multiplier),
        .i_bypass(i_mode == 3'd0), .o_product(product1));
    xrequant_reg_finish u_finish (.product0(product0), .product1(product1),
        .i_mode(i_mode), .i_shift(i_shift), .i_zout(i_zout), .i_packed(o_p2),
        .o_result(result), .o_error(arithmetic_error));
    always_comb begin
        o_result = 64'b0; o_exception = 1'b0; o_cause = 5'b0;
        if (illegal) begin o_exception = 1'b1; o_cause = 5'd2; end
        else if (o_scalar || o_p2) begin
            if (arithmetic_error) begin o_exception = 1'b1; o_cause = 5'd25; end
            else o_result = result;
        end
    end
endmodule
