module xrequant_reg_decode (
    input  logic [31:0] i_insn,
    output logic        o_custom_opcode,
    output logic        o_legal,
    output logic        o_cfg,
    output logic        o_set_zp,
    output logic        o_scalar,
    output logic        o_p2,
    output logic [4:0]  o_rd
);
assign o_custom_opcode = (i_insn[6:0] == 7'h5b); // custom-2 opcode
assign o_cfg    = ((i_insn & 32'hfff07fff) == 32'h0000005b); // xrequant.cfg rs1 | funct3 = 0
assign o_set_zp = ((i_insn & 32'hfe007fff) == 32'h0000105b); // xrequant.set_zp rs1, rs2 | funct3 = 1
assign o_scalar = ((i_insn & 32'hfe00707f) == 32'h0000205b); // xrequant rd, rs1, rs2 | funct3 = 2
assign o_p2     = ((i_insn & 32'hfe00707f) == 32'h0000305b); // xrequant.p2 rd, rs1, rs2 | funct3 = 3

assign o_legal = o_cfg || o_set_zp || o_scalar || o_p2;
assign o_rd = i_insn[11:7];

endmodule
