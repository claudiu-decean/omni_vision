# ADR-0003: nuScenes (mini, then trainval) as the first dataset; Waymo later through an adapter

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** @claudiu-decean, Claude

## Context
The distillation PoC needs automotive camera images, and the same data should later serve detection and planning. It has to be usable on a 32 GB M-series Mac.

## Decision
- We will start with nuScenes v1.0-mini (about 4 GB, 10 scenes, 6 cameras), read through a small in-repo JSON-table reader, and scale to trainval (about 204k camera images).
- Waymo Open (Perception and End-to-End Driving) is added later behind the same `DatasetAdapter` interface; for now there is a stub config.

## Consequences
- Positive: a small first download, plain JPEG and JSON files, and full multi-sensor data (lidar, radar, CAN, 3D boxes). It leads on to detection, tracking, prediction, nuPlan and NAVSIM planning, with no `nuscenes-devkit` dependency-pin issues.
- Negative / trade-offs: the licence is non-commercial, and the data has less scale and diversity than Waymo. The reader covers only the tables we need.
- Follow-ups: add a Waymo adapter (TFRecord/Parquet), an optional nuImages loader for 2D probes, and the devkit as an extra for 3D evaluation.

## Alternatives considered
- Waymo first: rejected for the PoC because of multi-TB downloads, TFRecord/Parquet tooling and the gated licence.
- BDD100K: rejected because it is 2D only and has no lidar or planning context.
- `nuscenes-devkit`: deferred because its heavy pins conflict with modern stacks.
