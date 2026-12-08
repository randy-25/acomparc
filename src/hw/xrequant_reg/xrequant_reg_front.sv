// Decode, validate and prepare operands. No multiplication or arithmetic-fault path.
module xrequant_reg_front (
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
    output logic o_illegal,

    output logic signed [63:0] operand0, 
    output logic signed [63:0] operand1, 
    output logic signed [63:0] multiplier
);

logic unused_opcode;
logic legal; 
logic cfg_data_ok;
logic parameters_ok;

logic [63:0] rs1, rs2;


assign rs1 = (i_insn[19:15] == 5'd0) ? 64'b0 : i_rs1;
assign rs2 = (i_insn[24:20] == 5'd0) ? 64'b0 : i_rs2;

assign cfg_data_ok = (rs1[63:9] == 55'b0) && (rs1[2:0] <= 3'd4) && ((rs1[2:0] == 3'd4) ? (rs1[8:3] <= 6'd31) : (rs1[8:3] != 6'd0));


xrequant_reg_decode u_decode (
    .i_insn(i_insn), 
    .o_custom_opcode(unused_opcode),
    .o_legal(legal), 
    .o_cfg(o_cfg), 
    .o_set_zp(o_set_zp),
    .o_scalar(o_scalar), 
    .o_p2(o_p2), 
    .o_rd(o_rd)
);

logic signed [63:0] s_rs2;
assign s_rs2 = $signed(rs2);

xrequant_reg_validate u_validate (
    .i_cfg_valid(i_cfg_valid), 
    .i_zp_valid(i_zp_valid),
    .i_packed(o_p2), 
    .i_mode(i_mode), 
    .i_shift(i_shift),
    .i_multiplier(s_rs2), 
    .i_zin(i_zin), 
    .i_zout(i_zout), 
    .o_ok(parameters_ok)
);

// preparing input operand from rs1
xrequant_reg_prepare u_prepare0 (
    .i_input(rs1), 
    .i_mode(i_mode), 
    .i_zin(i_zin), 
    .o_operand(operand0)
);

// preparing second value to requantize for xrequant.p2, also from rs1 because it is packed [int32, int32]
xrequant_reg_prepare u_prepare1 (
    .i_input({32'b0,rs1[63:32]}), 
    .i_mode(i_mode),
    .i_zin(i_zin), 
    .o_operand(operand1)
);

assign multiplier = $signed(rs2);
assign o_illegal = !legal || (o_cfg && !cfg_data_ok) || ((o_scalar || o_p2) && !parameters_ok);

endmodule
