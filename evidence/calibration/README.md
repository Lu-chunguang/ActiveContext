# Calibration and early warnings

Run `python -B verify.py` in this directory using Python 3.11 and NumPy. The script verifies file digests, recalculates the single-feature nearest-neighbor decisions and evaluates archived change scores. Both datasets are secondary analyses of earlier controlled, benign traffic. They address different questions from the 3,072-forecast benchmark. The script reads local files only.

## Which delay changed?

`latencies.csv.gz` preserves formal measurements from four of the seven conditions in the Mininet A0 experiment. A fixed 4 KiB HTTP reply used a fresh TCP connection. The shared 100 Mbit/s link had an added one-way delay of 5 or 15 ms in both directions, or the server waited 10 or 30 ms with zero configured link delay. Background traffic was off. The first 20 requests per condition in each run served as warmup and were excluded.

The first three columns give the chronological run number and the two imposed delays in milliseconds. The last two record the time from sending the HTTP request to receiving the first byte, and the observed SYN to SYN-ACK interval. The HTTP timer starts after connection establishment. The two timers select different portions of a request. The script uses only one measured feature at a time, with 11 nearest neighbors from run 0 and a vote over the two possible causes. It pools both delay magnitudes in the reference set and scores runs 1 and 2. Only two held-out runs support this contrast. Neither timer localizes an internal node.

## Did the user wait setting change?

`change_scores.csv.gz` contains the three archived test scores from the History temporal reanalysis. Blocks of 480 rows represent 32 document libraries in acquisition order. Each block includes 96 scored rounds for each of five conditions, after 16 initialization rounds per condition. In order, the condition codes mean shared waiting process (0), independent processes (1), user changes only (2), candidate changes only (3) and both stable (4). These codes are for scoring only.

Both fixed 4 KiB reads finished in randomized order before the user request, using a local service over TLS 1.3 and operating-system pipes. The three millisecond columns give the user's preceding imposed delay, the value before the reads and the value at the new user request. A new value different from the preceding one counts as a change. These settings define outcomes, not model inputs. The remaining columns contain probabilities from three separately fitted histogram gradient boosting classifiers.

- History uses the last 16 user and candidate durations. It includes the last user change, last absolute gap, fraction of pairs within 1.5 ms and median absolute gap.
- Contrast adds the current independent control duration and its absolute gap from the previous user duration.
- Candidate instead adds the current candidate duration and the corresponding gap.

Eight libraries trained the classifiers. Eight later libraries calibrated separate thresholds at a 1% false-positive budget, with strict inequality to trigger an alert. Held-out rates can exceed this budget. A 5,000-draw paired bootstrap resamples whole libraries. The high-confidence error count uses a probability of at least 0.9 for the wrong class, separately from the alert thresholds.

The timing and score extracts were checked against the original measurement and scoring manifests. The script recomputes reported results from these extracts. It does not train the classifiers or create fresh observations. Original payloads, timestamps, endpoints and document identities are omitted.
