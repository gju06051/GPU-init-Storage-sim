# Storage component tools

This directory contains independent SSD service, queue and cache component
utilities. They support mechanism tests and implementation work; component
results are not end-to-end GPU workload calibration.

The current simulator executes BaM device code. See the
[operator guide](../README.md) and [I/O architecture design](../../../docs/architecture/io_model.md)
for the supported path and the reusable service/transport/native-memory boundaries.
