# When a current read represents a user

Run `python -B verify.py` in this folder with Python 3.11. The check uses only the standard library. All durations and mean absolute errors (MAE) are in milliseconds. Both studies use measured, controlled, benign traffic. They have different clocks and populations.

## Varying the physical resources emulated by Mininet

Quick51 P1 recorded three clients, two parallel bidirectional trunks between Linux bridge pairs and two TLS backends. All five endpoints could use either trunk. Each direction ran at 100 Mbit/s with a controlled delay. Probe, witness and ordinary clients requested a fixed 2 KiB HTTP response over separate TLS 1.3 connections in that order within each one-second slot. The clock started just before TCP connection setup and stopped at the complete reply. The witness used the ordinary path and backend as an audit check. It never entered either estimator.

Each held-out schedule ran all four combinations of probe path sharing and backend sharing in randomized order, reusing the workload and delay schedule. No combination changed the ordinary endpoint placement. The two binary factors indicate whether the probe uses the same trunk or server as the ordinary client. The five schedule numbers indicate stable settings, two varying resource sets, variation on the ordinary resource set only, variation on the alternate resource set only, and synchronized changes respectively. The generator drew one-way delays from 1, 2, 4 and 7 ms and service waits from 1, 5, 11 and 17 ms. These choices define this workload's mix of disturbances.

`placement.csv` contains one pair per slot in 20 runs. Each run starts with ten unscored slots. For each of the next 20 the script compares the median of six preceding ordinary durations with the latest completed probe. Group membership is used only to report error. There are 100 targets per resource combination and one four-condition group per schedule. These are repeated observations within an emulation. The study cannot infer a route from a timing value.

## After two waits stop moving together

The separate local TLS study used generated document libraries, anonymous pipes and controlled service waits. Its timing window covers the ordinary task's first application exchange after session setup. Each library had one scheduled transition from shared to independent delays in the arm studied here. This excerpt includes the last 32 rounds before that transition and the first four starting with the transition. The latter yield 160 targets across 40 libraries. The transition location selects the scoring window retrospectively and is hidden from the rule.

`loss.csv` contains a sequential library number, relative offset and the measured probe and ordinary durations. `passive.json.gz` stores the frozen 80-tree histogram gradient boosting model fitted on 24 earlier libraries. It predicts from 16 completed ordinary waits. The first 16 rows initialize the predictor. The next 16 establish the rule's past comparisons. Each new completed observation then advances both histories.

The Local rule compares the absolute gap between the latest read and the passive forecast with the 16 preceding gaps. Among the eight nearest gaps it checks whether copying the probe had a smaller mean absolute error than the passive forecast. Only a strictly positive saving causes the rule to use the new probe. The window and threshold were selected on 16 earlier libraries. The rule retained the probe in 133 of the 160 early decisions. MAE increased from 2.119 to 3.486 ms. This exploratory result concerns a particular selection rule, separate from the later ActiveContext network.

## Evidence retained

The placement input was extracted from the test split of the Quick51 P1 pilot observation log and joined to the placement audit. The extraction checked the order and completion of every probe, witness and ordinary request against the recorded availability times. The local input was computed from the first exchange in each measured role in the AC Memory disconnect ledgers. Collection seals and the timing order were checked before exporting the durations. Both sets omit network addresses, raw timestamps, workload text and original identifiers. The verifier replays the forecasts from these durations. It does not conduct a new measurement or recheck the source clocks.

Original artifact SHA-256 digests for comparison with the source archive

| Source | Digest |
|---|---|
| Quick51 P1 observations | `229b2797d1089037958f00fb593213e2d360b3a7b5c6d218228af56b861f3701` |
| P1 association audit | `0dd12c7acc0e46378d1cf36f5c01726a4cdba8e8e411dc82492dbcd886147072` |
| AC Memory frozen model bank | `fc2f742c1a0c4c06fbc2e07f60da5baa80b82fdd62bf43fe3de4e9d1dde3ade3` |
| Transfer forecasts | `f00d008444ff4008ddb7a8b6b60d0892d4746600b19be0d5cfc7d0a42ed7ab7a` |
| Transfer outcomes | `bd9e570a2db9c8b465ecc188afdff210342dc22aa90b0653f1c56494344c66ac` |
