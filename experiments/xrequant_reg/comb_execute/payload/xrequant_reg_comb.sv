// Pure combinational ISA evaluation. No clock, request FSM or architectural
// writes. Callers register a result/fault and commit setup only at M completion.
module xrequant_reg_comb (
    input  logic [31:0] i_insn,
    input  logic [63:0] i_rs1, i_rs2,
    input  logic i_cfg_valid, i_zp_valid,
    input  logic [2:0] i_mode,
    input  logic [5:0] i_shift,
    input  logic signed [31:0] i_zin, i_zout,
    output logic o_cfg, o_set_zp,
    output logic o_scalar, o_p2,
    output logic [4:0] o_rd,
    output logic [63:0] o_result,
    output logic o_exception,
    output logic [4:0] o_cause
);
    logic unused_opcode, legal, cfg_data_ok, parameters_ok;
    logic [63:0] rs1, rs2;
    logic [5:0] first_shift;
    logic signed [63:0] operand0, operand1, first0, first1;
    logic signed [63:0] second0, second1, rounded0, rounded1;
    logic signed [127:0] product0, product1;
    logic first_error0, first_error1, final_error0, final_error1;
    logic [63:0] result0, result1;
    logic [55:0] unused_lane1_upper;
    assign unused_lane1_upper = result1[63:8];
    assign rs1 = (i_insn[19:15] == 5'd0) ? 64'b0 : i_rs1;
    assign rs2 = (i_insn[24:20] == 5'd0) ? 64'b0 : i_rs2;
    assign first_shift = (i_mode == 3'd4) ? 6'd31 : i_shift;
    assign cfg_data_ok = (rs1[63:9] == 55'b0) && (rs1[2:0] <= 3'd4) &&
                        ((rs1[2:0] == 3'd4) ? (rs1[8:3] <= 6'd31) : (rs1[8:3] != 6'd0));
    xrequant_reg_decode u_decode (.i_insn(i_insn), .o_custom_opcode(unused_opcode),
        .o_legal(legal), .o_cfg(o_cfg), .o_set_zp(o_set_zp),
        .o_scalar(o_scalar), .o_p2(o_p2), .o_rd(o_rd));
    xrequant_reg_validate u_validate (.i_cfg_valid(i_cfg_valid), .i_zp_valid(i_zp_valid),
        .i_packed(o_p2), .i_mode(i_mode), .i_shift(i_shift),
        .i_multiplier($signed(rs2)), .i_zin(i_zin), .i_zout(i_zout), .o_ok(parameters_ok));
    xrequant_reg_prepare u_prepare0 (.i_input(rs1), .i_mode(i_mode), .i_zin(i_zin), .o_operand(operand0));
    xrequant_reg_prepare u_prepare1 (.i_input({32'b0,rs1[63:32]}), .i_mode(i_mode),
        .i_zin(i_zin), .o_operand(operand1));
    xrequant_reg_multiply u_multiply0 (.i_operand(operand0), .i_multiplier($signed(rs2)),
        .i_bypass(i_mode == 3'd0), .o_product(product0));
    xrequant_reg_multiply u_multiply1 (.i_operand(operand1), .i_multiplier($signed(rs2)),
        .i_bypass(i_mode == 3'd0), .o_product(product1));
    xrequant_reg_round_first u_first0 (.i_product(product0), .i_shift(first_shift),
        .o_result(first0), .o_error(first_error0));
    xrequant_reg_round_first u_first1 (.i_product(product1), .i_shift(first_shift),
        .o_result(first1), .o_error(first_error1));
    xrequant_reg_round_second u_second0 (.i_value(first0), .i_shift(i_shift), .o_result(second0));
    xrequant_reg_round_second u_second1 (.i_value(first1), .i_shift(i_shift), .o_result(second1));
    assign rounded0 = (i_mode == 3'd4) ? second0 : first0;
    assign rounded1 = (i_mode == 3'd4) ? second1 : first1;
    xrequant_reg_finalize u_final0 (.i_value(rounded0), .i_mode(i_mode), .i_zout(i_zout),
        .o_result(result0), .o_error(final_error0));
    xrequant_reg_finalize u_final1 (.i_value(rounded1), .i_mode(i_mode), .i_zout(i_zout),
        .o_result(result1), .o_error(final_error1));
    always_comb begin
        o_result = 64'b0; o_exception = 1'b0; o_cause = 5'b0;
        if (!legal || (o_cfg && !cfg_data_ok) || ((o_scalar || o_p2) && !parameters_ok)) begin
            o_exception = 1'b1; o_cause = 5'd2;
        end else if (o_scalar || o_p2) begin
            if (first_error0 || final_error0 || (o_p2 && (first_error1 || final_error1))) begin
                o_exception = 1'b1; o_cause = 5'd25;
            end else o_result = o_p2 ? {48'b0,result1[7:0],result0[7:0]} : result0;
        end
    end
endmodule
