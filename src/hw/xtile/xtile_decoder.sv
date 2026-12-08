module xtile_decoder (
    // CPU decode-stage instruction
    input logic [31:0] i_instr,
    input logic        i_instr_valid,

    // Recognized XTILE instruction
    output logic o_is_xtile,

    // Individual instruction decode flags
    output logic o_cfg,
    output logic o_set_ab,
    output logic o_set_c,
    output logic o_set_zp,
    output logic o_run,

    // Source-register dependency information
    output logic o_uses_rs1,
    output logic o_uses_rs2
);


// Shared opcode and funct7 for all XTILE instructions
localparam logic [6:0] XTILE_OPCODE = 7'b0001011;
localparam logic [6:0] XTILE_FUNCT7 = 7'b0000000;

// funct3 selects the XTILE operation
localparam logic [2:0] XTILE_CFG    = 3'b000;
localparam logic [2:0] XTILE_SET_AB = 3'b001;
localparam logic [2:0] XTILE_SET_C  = 3'b010;
localparam logic [2:0] XTILE_SET_ZP = 3'b011;
localparam logic [2:0] XTILE_RUN    = 3'b100;


logic [6:0] w_opcode;
logic [6:0] w_funct7;
logic [2:0] w_funct3;
logic [4:0] w_rs1;
logic [4:0] w_rs2;
logic [4:0] w_rd;

assign w_opcode = i_instr[6:0];
assign w_rd = i_instr[11:7];
assign w_funct3 = i_instr[14:12];
assign w_rs1 = i_instr[19:15];
assign w_rs2 = i_instr[24:20];
assign w_funct7 = i_instr[31:25];

logic w_base_match;

assign w_base_match = i_instr_valid &&
                      (w_opcode == XTILE_OPCODE) &&
                      (w_funct7 == XTILE_FUNCT7) &&
                      (w_rd == 5'd0);


// xtile.cfg: one source register; rs2 must be x0
assign o_cfg = w_base_match &&
               (w_funct3 == XTILE_CFG) &&
               (w_rs2 == 5'd0);

// xtile.set_ab: both source registers are used
assign o_set_ab = w_base_match &&
                  (w_funct3 == XTILE_SET_AB);

// xtile.set_c: one source register; rs2 must be x0
assign o_set_c = w_base_match &&
                 (w_funct3 == XTILE_SET_C) &&
                 (w_rs2 == 5'd0);

// xtile.set_zp: both source registers are used
assign o_set_zp = w_base_match &&
                  (w_funct3 == XTILE_SET_ZP);

// xtile.run: neither source register is used
assign o_run = w_base_match &&
               (w_funct3 == XTILE_RUN) &&
               (w_rs1 == 5'd0) &&
               (w_rs2 == 5'd0);

// One of the five valid XTILE encodings was recognized
assign o_is_xtile = o_cfg    ||
                    o_set_ab ||
                    o_set_c  ||
                    o_set_zp ||
                    o_run;

// Instructions that read the first source register
assign o_uses_rs1 = o_cfg    ||
                    o_set_ab ||
                    o_set_c  ||
                    o_set_zp;

// Instructions that read the second source register
assign o_uses_rs2 = o_set_ab ||
                    o_set_zp;

endmodule