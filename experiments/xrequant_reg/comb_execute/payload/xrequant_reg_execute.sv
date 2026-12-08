// Wally integration: combinational arithmetic in E, setup/fault state in M.
// Forward pending older M-stage setup into E; no arithmetic busy/owner FSM.
module xrequant_reg_execute (
    input logic clk, reset,
    input logic InstrValidE, InstrValidM, XReqInstrE, XReqInstrM,
    input logic [31:0] XReqInsnE,
    input logic [63:0] ForwardedSrcAE, ForwardedSrcBE, PCE,
    input logic StallE, StallM, TrapM, RetM, CSRWriteFenceM,
    output logic XReqBusyE,
    output logic [63:0] XReqResultE,
    output logic XReqFaultM,
    output logic [4:0] XReqFaultCauseM,
    output logic XReqStallM
);
    logic active_e, active_m, redirect_m;
    logic [63:0] src_a_e, src_b_e, setup_a_m, setup_b_m;
    logic cfg_e, zp_e, unused_scalar_e, unused_p2_e, fault_e;
    logic [4:0] unused_rd_e, cause_e;
    logic [63:0] result_e;
    logic cfg_m, zp_m, fault_m;
    logic [4:0] cause_m;
    logic cfg_commit, zp_commit, cfg_forward, zp_forward;
    logic cfg_valid, zp_valid, cfg_valid_e, zp_valid_e, unused_cfg_data_ok;
    logic [2:0] mode, mode_e;
    logic [5:0] shift, shift_e;
    logic signed [31:0] zin, zout, zin_e, zout_e;
    logic [63:0] unused_pc_e;
    assign unused_pc_e = PCE; // CPU carries PC/instruction to M for precise traps.
    assign active_e = InstrValidE && XReqInstrE;
    assign active_m = InstrValidM && XReqInstrM;
    assign redirect_m = TrapM || RetM || CSRWriteFenceM;
    assign src_a_e = (XReqInsnE[19:15] == 5'd0) ? 64'b0 : ForwardedSrcAE;
    assign src_b_e = (XReqInsnE[24:20] == 5'd0) ? 64'b0 : ForwardedSrcBE;
    // Do not gate with FlushM: it can insert a bubble after the current M
    // instruction. These enables commit that current, successful instruction.
    assign cfg_commit = !reset && active_m && !StallM && !redirect_m && !fault_m && cfg_m;
    assign zp_commit = !reset && active_m && !StallM && !redirect_m && !fault_m && zp_m;
    xrequant_reg_cfg u_cfg (.clk(clk), .rst_n(!reset),
        .i_cfg_we(cfg_commit), .i_cfg_data(setup_a_m),
        .i_zp_we(zp_commit), .i_zin_data(setup_a_m), .i_zout_data(setup_b_m),
        .o_cfg_data_ok(unused_cfg_data_ok), .o_cfg_valid(cfg_valid), .o_zp_valid(zp_valid),
        .o_mode(mode), .o_shift(shift), .o_zin(zin), .o_zout(zout));
    // Like ordinary register forwarding: E observes the older pending setup
    // even before its write edge. Stalled M also holds E through core hazards.
    assign cfg_forward = active_m && cfg_m && !fault_m;
    assign zp_forward = active_m && zp_m && !fault_m;
    assign cfg_valid_e = cfg_valid || cfg_forward;
    assign zp_valid_e = zp_valid || zp_forward;
    assign mode_e = cfg_forward ? setup_a_m[2:0] : mode;
    assign shift_e = cfg_forward ? setup_a_m[8:3] : shift;
    assign zin_e = zp_forward ? $signed(setup_a_m[31:0]) : zin;
    assign zout_e = zp_forward ? $signed(setup_b_m[31:0]) : zout;
    xrequant_reg_comb u_comb (.i_insn(XReqInsnE), .i_rs1(src_a_e), .i_rs2(src_b_e),
        .i_cfg_valid(cfg_valid_e), .i_zp_valid(zp_valid_e), .i_mode(mode_e), .i_shift(shift_e),
        .i_zin(zin_e), .i_zout(zout_e), .o_cfg(cfg_e), .o_set_zp(zp_e),
        .o_scalar(unused_scalar_e), .o_p2(unused_p2_e), .o_rd(unused_rd_e),
        .o_result(result_e), .o_exception(fault_e), .o_cause(cause_e));
    assign XReqBusyE = 1'b0;
    assign XReqResultE = (!reset && active_e && !fault_e) ? result_e : 64'b0;
    // Faults are registered with their E->M slot, independent of TrapM's
    // combinational value. Preserve the existing M trap-priority/stall wiring.
    assign XReqFaultM = !reset && active_m && fault_m;
    assign XReqFaultCauseM = XReqFaultM ? cause_m : 5'b0;
    assign XReqStallM = XReqFaultM;
    always_ff @(posedge clk) begin
        if (reset || TrapM) begin
            cfg_m <= 1'b0; zp_m <= 1'b0; fault_m <= 1'b0; cause_m <= 5'b0;
            setup_a_m <= 64'b0; setup_b_m <= 64'b0;
        end else if (!StallM) begin
            cfg_m <= 1'b0; zp_m <= 1'b0; fault_m <= 1'b0; cause_m <= 5'b0;
            // When E is held and M advances, the next M slot is a bubble.
            // The old M setup still committed through the enables above.
            if (!StallE && active_e && !redirect_m) begin
                cfg_m <= cfg_e; zp_m <= zp_e;
                fault_m <= fault_e; cause_m <= cause_e;
                setup_a_m <= src_a_e; setup_b_m <= src_b_e;
            end
        end
    end
endmodule
