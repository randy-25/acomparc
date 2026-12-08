// Wally integration: two-cycle multiplication in E; mode 0/setup stay single-cycle
// First E cycle registers partials, second merges and rounds. Setup/fault commit in M
module xrequant_reg_execute (
    input logic clk, 
    input logic reset,

    input logic InstrValidE, 
    input logic InstrValidM, 
    input logic XReqInstrE, 
    input logic XReqInstrM,
    
    input logic [31:0] XReqInsnE,
    input logic [63:0] ForwardedSrcAE, 
    input logic [63:0] ForwardedSrcBE, 
    input logic [63:0] PCE,

    input logic StallE, 
    input logic StallM, 
    input logic TrapM, 
    input logic RetM, 
    input logic CSRWriteFenceM,

    output logic XReqBusyE,
    output logic [63:0] XReqResultE,
    output logic XReqFaultM,
    output logic [4:0] XReqFaultCauseM,
    output logic XReqStallM
);
logic active_e, active_m, redirect_m;

logic [63:0] src_a_e, src_b_e, setup_a_m, setup_b_m;
logic cfg_e, zp_e, scalar_e, p2_e, fault_e;

logic [4:0] unused_rd_e, cause_e;
logic [63:0] result_e, finish_result;
logic illegal_e, arithmetic_error, needs_multiply, partial_valid;
logic issue_partial;

logic signed [63:0] operand0, operand1, multiplier;
logic signed [96:0] low0, low1, low0_q, low1_q;
logic signed [95:0] high0, high1, high0_q, high1_q;
logic signed [127:0] merged0, merged1, product0, product1;

logic [2:0] mode_q, finish_mode;
logic [5:0] shift_q, finish_shift;
logic signed [31:0] zout_q, finish_zout;
logic packed_q, finish_packed;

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

// Do not gate with FlushM: it can insert a bubble after the current M instruction. These enables commit that current, successful instruction
assign cfg_commit = !reset && active_m && !StallM && !redirect_m && !fault_m && cfg_m;
assign zp_commit = !reset && active_m && !StallM && !redirect_m && !fault_m && zp_m;

xrequant_reg_cfg u_cfg (
    .clk(clk), 
    .rst_n(!reset),
    .i_cfg_we(cfg_commit), 
    .i_cfg_data(setup_a_m),
    .i_zp_we(zp_commit), 
    .i_zin_data(setup_a_m), 
    .i_zout_data(setup_b_m),
    .o_cfg_data_ok(unused_cfg_data_ok), 
    .o_cfg_valid(cfg_valid), 
    .o_zp_valid(zp_valid),
    .o_mode(mode), 
    .o_shift(shift), 
    .o_zin(zin), 
    .o_zout(zout)
);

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

xrequant_reg_front u_front (
    .i_insn(XReqInsnE), 
    .i_rs1(src_a_e), 
    .i_rs2(src_b_e),
    .i_cfg_valid(cfg_valid_e), 
    .i_zp_valid(zp_valid_e), 
    .i_mode(mode_e), 
    .i_shift(shift_e),
    .i_zin(zin_e), 
    .i_zout(zout_e), 
    .o_cfg(cfg_e), 
    .o_set_zp(zp_e),
    .o_scalar(scalar_e), 
    .o_p2(p2_e), 
    .o_rd(unused_rd_e), 
    .o_illegal(illegal_e),
    .operand0(operand0), 
    .operand1(operand1), 
    .multiplier(multiplier)
);

xrequant_reg_mul_partials u_partial0 (
    .i_operand(operand0), 
    .i_multiplier(multiplier),
    .o_low(low0), 
    .o_high(high0)
);

xrequant_reg_mul_partials u_partial1 (
    .i_operand(operand1), 
    .i_multiplier(multiplier),
    .o_low(low1), 
    .o_high(high1)
);

xrequant_reg_mul_merge u_merge0 (
    .i_low(low0_q), 
    .i_high(high0_q), 
    .o_product(merged0)
);

xrequant_reg_mul_merge u_merge1 (
    .i_low(low1_q), 
    .i_high(high1_q), 
    .o_product(merged1)
);

assign needs_multiply = (scalar_e || p2_e) && !illegal_e && (mode_e != 3'd0);

// Busy holds E while M may complete its older instruction and become a bubble.
// Do not gate issue with StallE: that includes this unit's own BusyE.
assign XReqBusyE = !reset && active_e && !redirect_m && needs_multiply && !partial_valid;
assign issue_partial = XReqBusyE && !StallM;

always_ff @(posedge clk) begin
    if (reset || redirect_m || !active_e) begin
        partial_valid <= 1'b0;
        low0_q <= '0; 
        low1_q <= '0; 
        
        high0_q <= '0; 
        high1_q <= '0;
        
        mode_q <= '0; 
        shift_q <= '0; 
        zout_q <= '0; 
        packed_q <= 1'b0;
    end else if (issue_partial) begin
        partial_valid <= 1'b1;
        
        low0_q <= low0; 
        low1_q <= low1; 
        
        high0_q <= high0; 
        high1_q <= high1;
        
        // Snapshot forwarded configuration as well as operands. The older pending M setup can commit and leave M on this very same edge.
        mode_q <= mode_e; 
        shift_q <= shift_e; 
        zout_q <= zout_e; 
        packed_q <= p2_e;
    end else if (!StallE && !StallM) begin
        partial_valid <= 1'b0;
    end
end

assign product0 = partial_valid ? merged0 : {{64{operand0[63]}},operand0};
assign product1 = partial_valid ? merged1 : {{64{operand1[63]}},operand1};

assign finish_mode = partial_valid ? mode_q : mode_e;
assign finish_shift = partial_valid ? shift_q : shift_e;
assign finish_zout = partial_valid ? zout_q : zout_e;
assign finish_packed = partial_valid ? packed_q : p2_e;

xrequant_reg_finish u_finish (
    .product0(product0), 
    .product1(product1),
    .i_mode(finish_mode), 
    .i_shift(finish_shift), 
    .i_zout(finish_zout),
    .i_packed(finish_packed), 
    .o_result(finish_result), 
    .o_error(arithmetic_error)
);

always_comb begin
    result_e = 64'b0; 
    fault_e = 1'b0; 
    cause_e = 5'b0;
    if (!partial_valid && illegal_e) begin
        fault_e = 1'b1; 
        cause_e = 5'd2; 
    end else if (partial_valid || ((scalar_e || p2_e) && !needs_multiply)) begin
        if (arithmetic_error) begin 
            fault_e = 1'b1; 
            cause_e = 5'd25;
        end else begin
            result_e = finish_result;
        end
    end
end

assign XReqResultE = (!reset && active_e && !redirect_m && !XReqBusyE && !fault_e) ? result_e : 64'b0;

// Faults are registered with their E->M slot, independent of TrapM's combinational value. Preserve the existing M trap-priority/stall wiring.
assign XReqFaultM = !reset && active_m && fault_m;
assign XReqFaultCauseM = XReqFaultM ? cause_m : 5'b0;
assign XReqStallM = XReqFaultM;

always_ff @(posedge clk) begin
    if (reset || TrapM) begin
        cfg_m <= 1'b0; 
        zp_m <= 1'b0; 
        fault_m <= 1'b0; 
        cause_m <= 5'b0;
        setup_a_m <= 64'b0; 
        setup_b_m <= 64'b0;
    end else if (!StallM) begin
        cfg_m <= 1'b0; 
        zp_m <= 1'b0; 
        fault_m <= 1'b0; 
        cause_m <= 5'b0;

        // When E is held and M advances, the next M slot is a bubble.
        // The old M setup still committed through the enables above.
        if (!StallE && active_e && !redirect_m) begin
            cfg_m <= cfg_e; 
            zp_m <= zp_e;
            
            fault_m <= fault_e; 
            cause_m <= cause_e;
            setup_a_m <= src_a_e; 
            setup_b_m <= src_b_e;
        end
    end
end

endmodule
