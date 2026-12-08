///////////////////////////////////////////
// wally-pipelinedsoc.sv
//
// Written: David_Harris@hmc.edu 6 November 2020
// Modified:
//
// Purpose: System on chip including pipelined processor and uncore memories/peripherals
//
// Documentation: RISC-V System on Chip Design
//
// A component of the CORE-V-WALLY configurable RISC-V project.
// https://github.com/openhwgroup/cvw
//
// Copyright (C) 2021-23 Harvey Mudd College & Oklahoma State University
//
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
//
// Licensed under the Solderpad Hardware License v 2.1 (the “License”); you may not use this file
// except in compliance with the License, or, at your option, the Apache License version 2.0. You
// may obtain a copy of the License at
//
// https://solderpad.org/licenses/SHL-2.1/
//
// Unless required by applicable law or agreed to in writing, any work distributed under the
// License is distributed on an “AS IS” BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
// either express or implied. See the License for the specific language governing permissions
// and limitations under the License.
////////////////////////////////////////////////////////////////////////////////////////////////

module wallypipelinedsoc import cvw::*; #(parameter cvw_t P)  (
  input  logic                clk,
  input  logic                reset_ext,        // external asynchronous reset pin
  output logic                reset,            // reset synchronized to clk to prevent races on release
  // AHB Interface
  input  logic [P.AHBW-1:0]   HRDATAEXT,
  input  logic                HREADYEXT, HRESPEXT,
  output logic                HSELEXT,
  // fpga debug signals
  input  logic                ExternalStall,
  // outputs to external memory, shared with uncore memory
  output logic                HCLK, HRESETn,
  output logic [P.PA_BITS-1:0]  HADDR,
  output logic [P.AHBW-1:0]     HWDATA,
  output logic [P.XLEN/8-1:0]   HWSTRB,
  output logic                HWRITE,
  output logic [2:0]          HSIZE,
  output logic [2:0]          HBURST,
  output logic [3:0]          HPROT,
  output logic [1:0]          HTRANS,
  output logic                HMASTLOCK,
  output logic                HREADY,
  // I/O Interface
  input  logic                TIMECLK,          // optional for CLINT MTIME counter
  input  logic [31:0]         GPIOIN,           // inputs from GPIO
  output logic [31:0]         GPIOOUT,          // output values for GPIO
  output logic [31:0]         GPIOEN,           // output enables for GPIO
  input  logic                UARTSin,          // UART serial data input
  output logic                UARTSout,         // UART serial data output
  input  logic                SPIIn,            // SPI pins in
  output logic                SPIOut,           // SPI pins out
  output logic [3:0]          SPICS,            // SPI chip select pins
  output logic                SPICLK,           // SPI clock
  input  logic                SDCIn,            // SDC DATA[0]     to     SPI DI
  output logic                SDCCmd,           // SDC CMD         from   SPI DO
  output logic [3:0]          SDCCS,            // SDC Card Detect from   SPI CS
  output logic                SDCCLK,           // SDC Clock       from   SPI Clock
  output logic [3:0]          PWMGPIO           // PWM GPIO output
);

  // Uncore signals
  logic [P.AHBW-1:0]          HRDATA;           // from AHB mux in uncore
  logic                       HRESP;            // response from AHB
  logic                       MTimerInt, MSwInt;// timer and software interrupts from CLINT
  logic [63:0]                MTIME_CLINT;      // from CLINT to CSRs
  logic                       MExtInt,SExtInt;  // from PLIC

  // XTILE NEW
  // CPU -> XTILE instruction information
  logic XTileCfgM;
  logic XTileSetABM;
  logic XTileSetCM;
  logic XTileSetZPM;
  logic XTileRunM;

  logic [P.XLEN-1:0] XTileSrc1M;
  logic [P.XLEN-1:0] XTileSrc2M;
  logic XTileSetupIssueM;

  logic w_xtile_cfg_we;
  logic w_xtile_set_ab_we;
  logic w_xtile_set_c_we;
  logic w_xtile_set_zp_we;

  logic [P.XLEN-1:0] r_xtile_a_base;
  logic [P.XLEN-1:0] r_xtile_bt_base;
  logic [P.XLEN-1:0] r_xtile_c_base;

  logic r_xtile_ab_written;
  logic r_xtile_c_written;

  logic signed [31:0] r_xtile_a_zp;
  logic signed [31:0] r_xtile_b_zp;
  logic               r_xtile_zp_written;

  logic [63:0] w_xtile_cfg_data;


  logic XTileStartM;
  logic XTileBusy;
  logic XTileDone;
  logic XTileError;

  logic [4:0]        XTileErrorCause;
  logic [P.XLEN-1:0] XTileErrorTval;


  // XTILE DMA -> arbiter: address and control
  logic [P.PA_BITS-1:0] dma_HADDR;
  logic [1:0]           dma_HTRANS;
  logic                 dma_HWRITE;
  logic [2:0]           dma_HSIZE;
  logic [2:0]           dma_HBURST;
  logic [3:0]           dma_HPROT;
  logic                 dma_HMASTLOCK;

  // XTILE DMA -> arbiter: write data
  logic [P.AHBW-1:0]   dma_HWDATA;
  logic [P.XLEN/8-1:0] dma_HWSTRB;

  // Arbiter -> XTILE DMA: response
  logic [P.AHBW-1:0] dma_HRDATA;
  logic              dma_HREADY;
  logic              dma_HRESP;

  // CPU EBU -> arbiter
  logic [P.PA_BITS-1:0] cpu_HADDR;
  logic [1:0]           cpu_HTRANS;
  logic                 cpu_HWRITE;
  logic [2:0]           cpu_HSIZE;
  logic [2:0]           cpu_HBURST;
  logic [3:0]           cpu_HPROT;
  logic                 cpu_HMASTLOCK;
  logic [P.AHBW-1:0]   cpu_HWDATA;
  logic [P.XLEN/8-1:0] cpu_HWSTRB;

  // Arbiter -> CPU EBU
  logic [P.AHBW-1:0] cpu_HRDATA;
  logic              cpu_HREADY;
  logic              cpu_HRESP;
  // XTILE END

  // synchronize reset to SOC clock domain
  synchronizer resetsync(.clk, .d(reset_ext), .q(reset));

  // instantiate processor and internal memories
  wallypipelinedcore #(P) core(.clk, .reset,
    .MTimerInt, .MExtInt, .SExtInt, .MSwInt, .MTIME_CLINT,
    // .HRDATA, .HREADY, .HRESP, .HCLK, .HRESETn, .HADDR, .HWDATA, .HWSTRB,
    // .HWRITE, .HSIZE, .HBURST, .HPROT, .HTRANS, .HMASTLOCK, .ExternalStall,
    .HCLK(HCLK),
    .HRESETn(HRESETn),

    .HADDR(cpu_HADDR),
    .HWDATA(cpu_HWDATA),
    .HWSTRB(cpu_HWSTRB),
    .HWRITE(cpu_HWRITE),
    .HSIZE(cpu_HSIZE),
    .HBURST(cpu_HBURST),
    .HPROT(cpu_HPROT),
    .HTRANS(cpu_HTRANS),
    .HMASTLOCK(cpu_HMASTLOCK),

    .HRDATA(cpu_HRDATA),
    .HREADY(cpu_HREADY),
    .HRESP(cpu_HRESP),

    .ExternalStall(ExternalStall),
    // XTILE NEW
    // XTILE instruction information
    .XTileCfgM(XTileCfgM),
    .XTileSetABM(XTileSetABM),
    .XTileSetCM(XTileSetCM),
    .XTileSetZPM(XTileSetZPM),
    .XTileRunM(XTileRunM),
    .XTileSrc1M(XTileSrc1M),
    .XTileSrc2M(XTileSrc2M),
    .XTileSetupIssueM (XTileSetupIssueM),
    
    .XTileStartM(XTileStartM),
    .XTileBusy(XTileBusy),
    .XTileDone(XTileDone),
    .XTileError(XTileError),

    .XTileErrorCause (XTileErrorCause),
    .XTileErrorTval  (XTileErrorTval)
    // XTILE END
   );
  // XTILE NEW
  assign w_xtile_cfg_we = XTileSetupIssueM && XTileCfgM;
  assign w_xtile_set_ab_we = XTileSetupIssueM && XTileSetABM;
  assign w_xtile_set_c_we = XTileSetupIssueM && XTileSetCM;
  assign w_xtile_set_zp_we = XTileSetupIssueM && XTileSetZPM;

  always_ff @(posedge clk) begin
      if (reset) begin
          r_xtile_a_base     <= '0;
          r_xtile_bt_base    <= '0;
          r_xtile_c_base     <= '0;

          r_xtile_ab_written <= 1'b0;
          r_xtile_c_written  <= 1'b0;
      end else begin
          if (w_xtile_set_ab_we) begin
              r_xtile_a_base     <= XTileSrc1M;
              r_xtile_bt_base    <= XTileSrc2M;
              r_xtile_ab_written <= 1'b1;
          end

          if (w_xtile_set_c_we) begin
              r_xtile_c_base    <= XTileSrc1M;
              r_xtile_c_written <= 1'b1;
          end
      end
  end

  always_ff @(posedge clk) begin
      if (reset) begin
          r_xtile_a_zp       <= '0;
          r_xtile_b_zp       <= '0;
          r_xtile_zp_written <= 1'b0;
      end else begin
          if (w_xtile_set_zp_we) begin
              r_xtile_a_zp <= $signed(XTileSrc1M[31:0]);
              r_xtile_b_zp <= $signed(XTileSrc2M[31:0]);

              r_xtile_zp_written <= 1'b1;
          end
      end
  end


  assign w_xtile_cfg_data = 64'(XTileSrc1M);

  xtile_top #(
      .P(P)
  ) u_xtile (
      .clk(clk),
      .rst_n(~reset),

      // CPU -> configuration register inside XTILE
      .i_cfg_we(w_xtile_cfg_we),
      .i_cfg_data_in(w_xtile_cfg_data),

      // CPU -> execution command and saved pointers
      .i_start(XTileStartM),
      .i_a_base(r_xtile_a_base[P.PA_BITS-1:0]),
      .i_bt_base(r_xtile_bt_base[P.PA_BITS-1:0]),
      .i_c_base(r_xtile_c_base[P.PA_BITS-1:0]),

      .i_a_zp(r_xtile_a_zp),
      .i_b_zp(r_xtile_b_zp),

      // XTILE -> CPU execution status
      .o_busy(XTileBusy),
      .o_done(XTileDone),
      .o_error(XTileError),

      // XTILE DMA -> arbiter
      .dma_HADDR(dma_HADDR),
      .dma_HTRANS(dma_HTRANS),
      .dma_HWRITE(dma_HWRITE),
      .dma_HSIZE(dma_HSIZE),
      .dma_HBURST(dma_HBURST),
      .dma_HPROT(dma_HPROT),
      .dma_HMASTLOCK(dma_HMASTLOCK),
      .dma_HWDATA(dma_HWDATA),
      .dma_HWSTRB(dma_HWSTRB),

      // Arbiter -> XTILE DMA
      .dma_HRDATA(dma_HRDATA),
      .dma_HREADY(dma_HREADY),
      .dma_HRESP(dma_HRESP)
  );



  xtile_ahb_arbiter #(
    .P(P)
  ) u_xtile_ahb_arbiter (
      .clk(clk),
      .rst_n(~reset),

      // CPU EBU -> arbiter
      .cpu_HADDR(cpu_HADDR),
      .cpu_HTRANS(cpu_HTRANS),
      .cpu_HWRITE(cpu_HWRITE),
      .cpu_HSIZE(cpu_HSIZE),
      .cpu_HBURST(cpu_HBURST),
      .cpu_HPROT(cpu_HPROT),
      .cpu_HMASTLOCK(cpu_HMASTLOCK),
      .cpu_HWDATA(cpu_HWDATA),
      .cpu_HWSTRB(cpu_HWSTRB),

      // Arbiter -> CPU EBU
      .cpu_HRDATA(cpu_HRDATA),
      .cpu_HREADY(cpu_HREADY),
      .cpu_HRESP(cpu_HRESP),

      // XTILE DMA -> arbiter
      .dma_HADDR(dma_HADDR),
      .dma_HTRANS(dma_HTRANS),
      .dma_HWRITE(dma_HWRITE),
      .dma_HSIZE(dma_HSIZE),
      .dma_HBURST(dma_HBURST),
      .dma_HPROT(dma_HPROT),
      .dma_HMASTLOCK(dma_HMASTLOCK),
      .dma_HWDATA(dma_HWDATA),
      .dma_HWSTRB(dma_HWSTRB),

      // Arbiter -> XTILE DMA
      .dma_HRDATA(dma_HRDATA),
      .dma_HREADY(dma_HREADY),
      .dma_HRESP(dma_HRESP),

      // Arbiter -> shared bus toward uncore
      .HADDR(HADDR),
      .HTRANS(HTRANS),
      .HWRITE(HWRITE),
      .HSIZE(HSIZE),
      .HBURST(HBURST),
      .HPROT(HPROT),
      .HMASTLOCK(HMASTLOCK),
      .HWDATA(HWDATA),
      .HWSTRB(HWSTRB),

      // Uncore -> arbiter
      .HRDATA(HRDATA),
      .HREADY(HREADY),
      .HRESP(HRESP)
  );
  // XTILE END

   

  // instantiate uncore if a bus interface exists
  if (P.BUS_SUPPORTED) begin : uncoregen // Hack to work around Verilator bug https://github.com/verilator/verilator/issues/4769
    uncore #(P) uncore(.HCLK, .HRESETn, .TIMECLK,
      .HADDR, .HWDATA, .HWSTRB, .HWRITE, .HSIZE, .HBURST, .HPROT, .HTRANS, .HMASTLOCK, .HRDATAEXT,
      .HREADYEXT, .HRESPEXT, .HRDATA, .HREADY, .HRESP, .HSELEXT,
      .MTimerInt, .MSwInt, .MExtInt, .SExtInt, .GPIOIN, .GPIOOUT, .GPIOEN, .UARTSin,
      .UARTSout, .MTIME_CLINT, .SPIIn, .SPIOut, .SPICS, .SPICLK, .SDCIn, .SDCCmd, .SDCCS, .SDCCLK, .PWMGPIO);
  end else begin
    assign {HRDATA, HREADY, HRESP, HSELEXT, MTimerInt, MSwInt, MExtInt, SExtInt,
            MTIME_CLINT, GPIOOUT, GPIOEN, UARTSout, SPIOut, SPICS, SPICLK, SDCCmd, SDCCS, SDCCLK, PWMGPIO} = '0;
  end


endmodule
