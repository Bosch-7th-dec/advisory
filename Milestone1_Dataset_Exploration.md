# Milestone 1: Dataset Exploration (Loghub)

_BGSW Hackathon · generated 2026-12-07 · script: [scripts/explore_dataset.py](scripts/explore_dataset.py) · raw outputs: [reports/](reports/)_

## 1. Summary

- **What the dataset is.** `dataset/loghub` is a clone of the public **Loghub** benchmark (logpai/loghub). It holds **16 log sources** in 6 categories (distributed systems, supercomputers, OSes, mobile, server apps, standalone software). Each source has **exactly 2,000 raw lines**, which comes to **32,000 events, about 4.4 MB of raw logs**. Each source also has a pre-parsed `*_structured.csv` (fields + `EventId` + `EventTemplate`) and a `*_templates.csv` (ground-truth templates). Nothing is compressed, so there was nothing to extract into `dataset_extracted/`.
- **Formats.** Every source is plain-text single-line logs, each in its own format: Log4j-style (HDFS, Hadoop, Spark, Zookeeper, OpenStack), BSD syslog (Linux, Mac, OpenSSH, Thunderbird), Apache error log, Android logcat, Windows CBS, pipe-delimited (HealthApp), and RAS/epoch-prefixed (BGL, HPC). There is no JSON and no multiline stack traces (raw lines = structured rows for all 16).
- **Ground truth.** **BGL** carries per-line anomaly labels: 143 of 2,000 (7.15%) are alerts in 12 classes, led by `KERNDTLB` (60) and `KERNSTOR` (30). Thunderbird has a label column, but this 2k slice is 100% normal. All 16 sources ship ground-truth templates: 1,363 templates in total, from 6 (Apache) to 341 (Mac).
- **Where the signal is.** By ERROR/FATAL share: **OpenSSH 69%** (brute-force auth failures), **Apache 30%** (`mod_jk ... error state`), **Linux 27%** (auth failures), **BGL 20%** (kernel FATALs), **Mac 14%**, **Hadoop 7.6%** (`ERROR IN CONTACTING RM` with retry storms). The best numeric metrics are OpenStack API latency (p95 0.38 s, 41 HTTP 404s), HDFS block size, Spark task timings and Proxifier bytes/lifetime.
- **Best candidates for the next milestones.** **HDFS** (block-ID request flows), **OpenStack** (request/instance UUIDs across 10 nova components, latency and status), **Hadoop** (attempt and container IDs, a clear RM-outage incident) and **BGL** (labelled anomalies) cover anomaly detection, request tracing and RCA. **OpenSSH/Linux** suit a security (brute-force) demo.

## 2. Dataset inventory

71 files (excluding `.git`, 7.4 MB) totalling 11.0 MB. Full list: [reports/inventory.csv](reports/inventory.csv).

| Source | Category | Raw log (bytes) | Lines | Structured CSV | Templates | Time span (parsed) | Labels |
|---|---|---:|---:|:-:|---:|---|:-:|
| Android | Mobile | 279,076 | 2,000 | ✓ | 166 | 03-17 16:13 → 16:16 (2.5 min) | – |
| Apache | Server app | 171,239 | 2,000 | ✓ | 6 | 2005-12-04 → 12-05 (38.5 h) | – |
| BGL | Supercomputer | 317,150 | 2,000 | ✓ | 120 (+378 full-set) | 2005-06-03 → 2006-01-03 (214 d) | ✓ |
| HDFS | Distributed | 287,848 | 2,000 | ✓ | 14 (+31 full-set) | 2008-11-09 → 11-11 (37.7 h) | – (block labels only in full set) |
| HPC | Supercomputer | 151,178 | 2,000 | ✓ | 46 | 2003-08 → 2006-04 (995 d) | – |
| Hadoop | Distributed | 384,948 | 2,000 | ✓ | 114 | 2015-10-18 18:01 → 18:10 (9 min) | – |
| HealthApp | Mobile | 187,456 | 2,000 | ✓ | 75 | 2017-12-23 22:15 → 01:02 (2.8 h) | – |
| Linux | OS | 216,485 | 2,000 | ✓ | 118 | Jun 14 → Jul 27 (43 d, no year) | – |
| Mac | OS | 319,414 | 2,000 | ✓ | 341 | Jul 1 → Jul 8 (7 d, no year) | – |
| OpenSSH | Server app | 225,216 | 2,000 | ✓ | 27 | Dec 10 06:55 → 11:04 (4.2 h, no year) | – |
| OpenStack | Distributed | 595,119 | 2,000 | ✓ | 43 | 2017-05-16 00:00 → 00:14 (15 min) | – |
| Proxifier | Standalone | 238,961 | 2,000 | ✓ | 8 | 07-26 → 10-30 (no year) | – |
| Spark | Distributed | 196,268 | 2,000 | ✓ | 36 | 2017-06-09 20:10:40 → 20:11:11 (31 s) | – |
| Thunderbird | Supercomputer | 325,192 | 2,000 | ✓ | 149 | 2005-11-09 20:01 → 20:15 (15 min) | ✓ (all normal) |
| Windows | OS | 285,433 | 2,000 | ✓ | 50 | 2016-09-28 04:30 → 09-29 02:04 (21.6 h) | – |
| Zookeeper | Distributed | 279,891 | 2,000 | ✓ | 50 | 2015-07-29 → 08-25 (26.7 d) | – |

Each folder also has a `README.md` describing the source. The full-size datasets (up to 30 GB) are linked from `dataset/loghub/README.md` on Zenodo; only the 2k samples are local.

## 3. Log formats and schema per source

Timestamps carry **no timezone** in any source, so treat them as local server time. Epoch fields (BGL `Timestamp`, HPC `Time`, Thunderbird `Timestamp`) are UTC seconds. All 16 sources parsed at **100%** with the formats below.

| Source | Format family | Timestamp format | Level field | Component / service | Host / node | IDs |
|---|---|---|---|---|---|---|
| HDFS | Log4j-like | `yyMMdd HHmmss` | INFO/WARN | `dfs.DataNode$PacketResponder`, `dfs.FSNamesystem` … | IPs in message | `blk_<id>`, Pid |
| Hadoop | Log4j | `yyyy-MM-dd HH:mm:ss,SSS` | INFO/WARN/ERROR/FATAL | Java class + `[thread]` | – | `attempt_*`, `container_*`, `appattempt_*` |
| Spark | Log4j | `yy/MM/dd HH:mm:ss` | INFO only | `executor.Executor`, `storage.BlockManager` … | – | TID, stage, `rdd_*` |
| Zookeeper | Log4j | `yyyy-MM-dd HH:mm:ss,SSS` | INFO/WARN/ERROR | `[thread:Class@line]` | myid / IPs | session ids (hex) |
| OpenStack | oslo.log | `<file> yyyy-MM-dd HH:mm:ss.SSS` | INFO/WARNING | `nova.compute.manager`, `nova.osapi_compute.wsgi.server` … | logfile name | `req-<uuid>`, instance UUID |
| BGL | RAS | epoch + `yyyy-MM-dd-HH.mm.ss.ffffff` | INFO/WARNING/SEVERE/ERROR/FATAL | KERNEL/APP/MMCS/DISCOVERY/HARDWARE | node location `R02-M1-N0-C:J12-U11` | – |
| HPC | custom space-separated | epoch seconds | (none; `State`/`Flag`) | node, switch_module, gige, unix.hw | `node-246`, `gige7` | LogId |
| Thunderbird | syslog + label prefix | epoch + `MMM d HH:mm:ss` | (none) | process (`ntpd`, `gmetad`, `ib_sm.x`) | `dn228`, `tbird-admin1` | PID |
| Linux | BSD syslog | `MMM d HH:mm:ss` (no year) | (none) | `sshd(pam_unix)`, `ftpd`, `kernel` | `combo` | PID |
| Mac | BSD syslog | `MMM d HH:mm:ss` (no year) | (none) | `kernel`, `com.apple.*`, apps | `calvisitor-*`, `authorMacBook-Pro` | PID |
| OpenSSH | BSD syslog | `MMM d HH:mm:ss` (no year) | (none) | `sshd` | `LabSZ` | sshd PID = session |
| Apache | Apache error log | `[EEE MMM dd HH:mm:ss yyyy]` | notice/error | (mod_jk) | client IP | – |
| Android | logcat threadtime | `MM-dd HH:mm:ss.SSS` (no year) | V/D/I/W/E | tag (`PowerManagerService` …) | – | Pid, Tid |
| HealthApp | pipe-delimited | `yyyyMMdd-HH:mm:ss:SSS` | (none) | `Step_LSC`, `Step_SPUtils` … | – | Pid |
| Proxifier | bracketed | `[MM.dd HH:mm:ss]` (no year) | (none) | program (`chrome.exe` …) | target host:port | – |
| Windows | CBS log | `yyyy-MM-dd HH:mm:ss,` | Info only | CBS/CSI | – | session ids |

### Example lines → parsed fields

**HDFS**
```
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
```
| Date | Time | Pid | Level | Component | Content | EventId | EventTemplate |
|---|---|---|---|---|---|---|---|
| 081109 | 203615 | 148 | INFO | dfs.DataNode$PacketResponder | PacketResponder 1 for block blk_38865049064139660 terminating | E10 | `PacketResponder <*> for block blk_<*> terminating` |

**OpenStack**
```
nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-... 113d3a99... 54fadb41... - - -] 10.11.10.1 "GET /v2/54fadb.../servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
```
| Logrecord | Date | Time | Pid | Level | Component | ADDR | Content (metrics) |
|---|---|---|---|---|---|---|---|
| nova-api.log.1… | 2017-05-16 | 00:00:00.008 | 25746 | INFO | nova.osapi_compute.wsgi.server | req-38101a0b… user project | `GET …` → status=200, len=1893, time=0.2478 s |

**BGL** (labelled)
```
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
```
| Label | Timestamp | Date | Node | Time | Type | Component | Level | Content |
|---|---|---|---|---|---|---|---|---|
| `-` (normal; otherwise alert class such as `KERNDTLB`) | 1117838570 | 2005.06.03 | R02-M1-N0-C:J12-U11 | 2005-06-03-15.42.50.675872 | RAS | KERNEL | INFO | instruction cache parity error corrected |

**Hadoop**
```
2015-10-18 18:01:47,978 INFO [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Created MRAppMaster for application appattempt_1445144423722_0020_000001
```
Fields: Date, Time, Level, Process (`main`), Component (class), Content.

**OpenSSH / Linux (syslog)**
```
Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186
Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4
```
Fields: Month, Day, Time, Host, Component, PID, Content.

**Others (one line each)**
```
[Sun Dec 04 04:47:44 2005] [error] mod_jk child workerEnv in error state 6                                  # Apache
17/06/09 20:10:40 INFO executor.CoarseGrainedExecutorBackend: Registered signal handlers for [TERM, HUP, INT] # Spark
2015-07-29 19:04:12,394 - INFO  [/10.10.34.11:3888:QuorumCnxManager$Listener@493] - Received connection request /10.10.34.11:45307  # Zookeeper
134681 node-246 unix.hw state_change.unavailable 1077804742 1 Component State Change: Component "alt0" is in the unavailable state (HWID=3180)  # HPC
- 1131566461 2005.11.09 dn228 Nov 9 12:01:01 dn228/dn228 crond(pam_unix)[2915]: session closed for user root  # Thunderbird
03-17 16:13:38.819  1702  8671 D PowerManagerService: acquire lock=233570404, flags=0x1, tag="View Lock", ...    # Android
20171223-22:15:29:606|Step_LSC|30002312|onStandStepChanged 3579                                            # HealthApp
[10.30 16:49:06] chrome.exe - proxy.cse.cuhk.edu.hk:5070 open through proxy proxy.cse.cuhk.edu.hk:5070 HTTPS  # Proxifier
2016-09-28 04:30:30, Info                  CBS    Loaded Servicing Stack v6.1.7601.23505 with Core: ...     # Windows
Jul  1 09:01:05 calvisitor-10-105-160-95 com.apple.CDScheduler[43]: Thermal pressure state: 1 Memory pressure state: 0  # Mac
```

## 4. Key services and components

| Source | Distinct components | Top components (events) | Hosts/nodes |
|---|---:|---|---:|
| HDFS | 6 | FSNamesystem 659 · DataNode$PacketResponder 603 · DataNode$DataXceiver 454 · FSDataset 263 | IPs in msg |
| Hadoop | 31 | ipc.Client 622 · RMContainerAllocator 457 · hdfs.LeaseRenewer 326 · TaskAttemptListenerImpl 314 | 1 |
| Spark | 18 | executor.Executor 606 · python.PythonRunner 375 · CoarseGrainedExecutorBackend 308 · BlockManager 257 | 1 |
| Zookeeper | 70 | QuorumCnxManager$SendWorker 574 · $RecvWorker 554 · $Listener 299 · NIOServerCnxn 88 | 3-node quorum |
| OpenStack | 10 | osapi_compute.wsgi.server 809 · libvirt.imagecache 336 · compute.manager 262 · metadata.wsgi.server 208 · compute.claims 168 | multiple compute nodes |
| BGL | 5 | KERNEL 1,820 · APP 107 · DISCOVERY 35 · MMCS 35 · HARDWARE 3 | **1,778 node locations** |
| HPC | 11 | node 583 · switch_module 582 · gige 431 · action 143 · unix.hw 105 | 298 |
| Thunderbird | 73 | gmetad 830 · ntpd 571 · ib_sm.x 186 · ACPI 65 | 491 |
| Linux | 30 | ftpd 916 · sshd(pam_unix) 677 · su(pam_unix) 172 · kernel 76 | 1 |
| Mac | 66 | kernel 775 · com.apple.cts 166 · corecaptured 158 · QQ 75 · Microsoft Word 72 | 38 |
| OpenSSH | 1 (sshd) | 519 sshd sessions (PIDs) | 1 |
| Android | 19 | PhoneStatusBar 507 · PowerManagerService 387 · DisplayPowerController 255 · ActivityManager 253 | 1 |
| HealthApp | 20 | Step_LSC 710 · Step_SPUtils 494 · Step_ExtSDM 482 · Step_StandReportReceiver 171 | 1 |
| Proxifier | 32 programs | chrome.exe 1,529 · Dropbox.exe 91 · WeChat.exe 69 · YodaoDict.exe 61 | – |
| Windows | 2 | CBS 1,973 · CSI 27 | 1 |
| Apache | 1 | mod_jk / httpd | – |

**Request-flow / correlation IDs found (cross-component tracing):**

| Source | ID type | Unique IDs | Mean events / ID | IDs spanning >1 component |
|---|---|---:|---:|---:|
| HDFS | `blk_<id>` | 2,200 | 1.1 (in 2k sample) | 5 (full dataset: ~29 events/block over NameNode + DataNodes) |
| OpenStack | instance/request UUID | 45 | 18.4 | 23 (compute.manager ↔ claims ↔ libvirt ↔ api) |
| Hadoop | `attempt_*` / `container_*` | 14 / 11 | 29.3 / 3.4 | 12 / 10 |
| Spark | `attempt_*` (output commit) / `TID` | 30 / 305 | 2.0 / 2.0 | 30 / 0 |
| OpenSSH | sshd PID (= login session) | 519 | 3.9 | – |

## 5. Key events and top message templates

### 5.1 Event categories (keyword match on message, count of lines)

| Source | startup | shutdown/terminate | error/exception | failure | timeout | retry | auth failure | connection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HDFS | 1 | 311 | 80 | 0 | 0 | 0 | 0 | 0 |
| Hadoop | 141 | 3 | 159 | 338 | 6 | **472** | 0 | 154 |
| Spark | 422 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Zookeeper | 2 | 13 | 345 | 0 | **90** | 0 | 0 | **726** |
| OpenStack | 24 | 43 | 21 | 0 | 0 | 0 | 0 | 0 |
| BGL | 0 | 12 | 253 | 36 | 9 | 2 | 20 | 26 |
| HPC | 69 | 0 | 20 | 8 | 1 | 0 | 0 | 93 |
| Thunderbird | 16 | 0 | 2 | 45 | 0 | 5 | 0 | 21 |
| Linux | 9 | 49 | 1 | 538 | 1 | 0 | **536** | 931 |
| Mac | 195 | 37 | 154 | 143 | 8 | 0 | 36 | 76 |
| OpenSSH | 3 | 0 | 48 | 1,108 | 0 | 0 | **1,259** | 503 |
| Apache | 0 | 0 | 539 | 0 | 0 | 0 | 0 | 0 |
| Windows | 8 | 3 | 0 | 250 | 0 | 0 | 0 | 0 |
| Proxifier | 0 | 0 | 97 | 26 | 0 | 0 | 0 | 97 |
| Android / HealthApp | 29 / 15 | 0 | 0 | 0 / 4 | 0 | 0 | 0 | 0 |

("shutdown" in HDFS is `PacketResponder … terminating`, which is normal end-of-write, not a crash.)

### 5.2 Top templates (ground-truth `EventTemplate`) for the key sources

| Source | EventId | Template | Count |
|---|---|---|---:|
| HDFS | E6 | `BLOCK* NameSystem.addStoredBlock: blockMap updated: <*>:<*> is added to blk_<*> size <*>` | 314 |
| HDFS | E10 | `PacketResponder <*> for block blk_<*> terminating` | 311 |
| HDFS | E13 / E11 | `Receiving block blk_<*> src … dest …` / `Received block blk_<*> of size <*> from /<*>` | 292 / 292 |
| HDFS | E9 | `Deleting block blk_<*> file /<*>/blk_<*>` | 263 |
| HDFS (WARN) | E3 | `<*>:<*>:Got exception while serving blk_<*> to /<*>:` | 80 |
| Hadoop | E10 | `Address change detected. Old: <*> New: <*>` | 476 |
| Hadoop | E44 | `Failed to renew lease for [DFSClient_…] for <*> seconds. Will retry shortly ...` | 326 |
| Hadoop | E80 | `Progress of TaskAttempt attempt_<*> is : <*>` | 289 |
| Hadoop (ERROR) | E38 | `ERROR IN CONTACTING RM.` | 147 |
| Hadoop | E91 | `Retrying connect to server: <*>. Already tried <*> time(s); retry policy is …` | 146 |
| OpenStack | E25 | `<*> "GET <*>" status: <*> len: <*> time: <*>` | 931 |
| OpenStack | E27 / E34 / E35 | image-cache audit (`Active base files`, `image … checking`, `in use`) | 82 each |
| OpenStack | E26 | `<*> "POST <*>" status: <*> len: <*> time: <*>` | 64 |
| OpenStack (WARNING) | E33 / E40 | `HTTP exception thrown: No instances found…` / `instance sync … did not match` | 31 total |
| Zookeeper (WARN) | E24 | `Interrupted while waiting for message on queue` | 314 |
| Zookeeper | E40 | `Received connection request /<*>:<*>` | 299 |
| Zookeeper (WARN) | E11 | `Connection broken for id <*>, my id = <*>, error =` | 291 |
| Zookeeper (ERROR) | – | `Unexpected exception causing shutdown while sock still open` | 12 |
| BGL | E67 | `generating core.<*>` | 721 |
| BGL | E70 | `iar <*> dear <*>` | 208 |
| BGL | E4 / E3 | `<*> floating point / double-hummer alignment exceptions` | 121 / 109 |
| BGL (FATAL) | – | `data TLB error interrupt` (label KERNDTLB) | 60 |
| BGL (FATAL) | – | `idoproxydb hit ASSERT condition …` | 35 |
| OpenSSH | E24 | `Received disconnect from <*>: <*>: Bye Bye [preauth]` | 413 |
| OpenSSH | E20 | `pam_unix(sshd:auth): authentication failure; … rhost=<*> user=<*>` | 384 |
| OpenSSH | E9 / E10 | `Failed password for [invalid user] <*> from <*> port <*> ssh2` | 383 / 135 |
| Linux | E29 | `connection from <*> (<*>) at <*>` (ftpd) | 909 |
| Linux | E18 / E16 | `authentication failure; … rhost=<*> [user=root]` | 351 / 117 |
| Apache | E1 / E2 | `jk2_init() Found child <*> in scoreboard slot <*>` / `workerEnv.init() ok <*>` | 836 / 569 |
| Apache (error) | E3 | `mod_jk child workerEnv in error state <*>` | 539 |
| Spark | E35 | `Times: total = <*>, boot = <*>, init = <*>, finish = <*>` | 375 |
| Spark | E24 / E9 | `Running task <*> in stage <*> (TID <*>)` / `Finished task … <*> bytes result sent to driver` | 305 / 300 |
| Thunderbird | E32 | `data_thread() got not answer from any [Thunderbird_<*>] datasource` | 819 |
| Windows | E20 / E18 | `Failed to get next element / Expecting attribute name [HRESULT … CBS_E_MANIFEST_INVALID_ITEM]` | 224 / 224 |
| Proxifier | E2 / E8 | `open through proxy … HTTPS` / `close, <*> bytes sent, <*> bytes received, lifetime <*>` | 954 / 947 |

The top-10 templates for every source are in `reports/exploration_stats.json` (`top_templates`, `top_error_templates`).

### 5.3 Levels and error rates

| Source | Level source | ERROR+FATAL | WARN | Error rate |
|---|---|---:|---:|---:|
| OpenSSH | inferred | 1,379 | 0 | **68.95%** |
| Apache | native | 595 | 0 | **29.75%** |
| Linux | inferred | 541 | 0 | **27.05%** |
| BGL | native | 395 (347 FATAL) | 8 | **19.75%** |
| Mac | inferred | 286 | 0 | 14.30% |
| Hadoop | native | 152 (2 FATAL) | 808 | 7.60% |
| Proxifier | inferred | 97 | 0 | 4.85% |
| Thunderbird | inferred | 69 | 0 | 3.45% |
| HPC | inferred | 29 | 0 | 1.45% |
| Zookeeper | native | 13 | **1,318** | 0.65% |
| HealthApp | inferred | 4 | 0 | 0.20% |
| Android | native | 3 | 170 | 0.15% |
| HDFS | native | 0 | 80 | 0.00% |
| OpenStack | native | 0 | 31 | 0.00% |
| Spark | native | 0 | 0 | 0.00% |
| Windows | native (all `Info`) | 0 (but 250 "Failed" lines) | 0 | 0.00% |

"Inferred" means the source has no level field, so a line was marked ERROR when its message matched an error/fail/denied/timeout/exception keyword list.

![Level mix](reports/levels_per_system.png)
![Error rate](reports/error_rate_per_system.png)
![Template diversity](reports/templates_per_system.png)

## 6. Metrics found in messages

| Source | Metric | n | min | mean | p95 | max | Use |
|---|---|---:|---:|---:|---:|---:|---|
| OpenStack | API response time (s) | 1,017 | 0.0005 | 0.234 | **0.384** | 0.712 | latency SLO / anomaly |
| OpenStack | HTTP status | 1,017 | 200 ×933, **404 ×41**, 204 ×22, 202 ×21 | | | | error-rate KPI |
| OpenStack | response length (bytes) | 1,017 | 117 | 1,425 | 1,910 | 23,370 | |
| OpenStack | vcpus/memory/disk claims, "Took X seconds to spawn/build" | ~30–60 | | | | | capacity & lifecycle timing |
| HDFS | block size (bytes) | 608 | 3.5 M | 64.1 M | 67.1 M | 67.1 M (64 MiB) | |
| Spark | `Times: total` (ms) | 375 | 37 | 55.7 | 54 | 1,114 | task-time outliers |
| Spark | `init` (ms) | 375 | 4 | 271 | 732 | 8,827 | |
| Spark | "in X ms" durations | 37 | 8 | 36.9 | 64.8 | 716 | |
| Hadoop | task progress (0–1) | 289 | 0.02 | 0.30 | 0.67 | 1.0 | stalled-task detection |
| Hadoop | container memory (MB) / vCores | 148 | 0 / −27 | 588 / −25 | | 10,240 / 32 | negative vCores = resource anomaly |
| Hadoop | retry count (`Already tried N`) | 146 | maxRetries=10, sleepTime=1000 ms | | | | retry storm |
| Zookeeper | notification timeout (ms) | 37 | 3,200 | 58,465 | 60,000 | 60,000 | leader-election backoff |
| HPC | ambient temperature | 297 | 23 | 29.8 | 35 | 37 | hardware anomaly |
| Proxifier | bytes sent / received | 355 | 0 / 0 | 284 / 160 | 941 / 593 | 1,020 / 892 | |
| Proxifier | connection lifetime (s) | 235 | 1 | 32 | 60 | 900 | |
| Mac | durations "in X ms" | 20 | 0 | 2,903 | 9,448 | 28,003 | |
| Mac | thermal / memory pressure state | 79 | 0 | 0.28 | 1 | 3 | |
| HealthApp | totalCalories / totalAltitude / step counts | ~240 | | | | | domain KPIs (IoT-like) |
| Windows | ApplicableState / CurrentState | 558 | 0 | ~100 | 112 | 112 | |

![OpenStack latency](reports/openstack_latency.png)

## 7. Time profile and notable spikes and incidents

![Timelines](reports/timelines.png)

Bins: 1 min (span ≤ 6 h), 1 h (≤ 14 d), else 1 day. A spike is a bin with z-score > 3.

| Source | Peak bin | Peak count | Incident / observation |
|---|---|---:|---|
| **Hadoop** | 18:04 (per min) | 268 | From about 18:05, `ERROR IN CONTACTING RM` (147) appears together with `Retrying connect to server … Already tried N` (146), `NoRouteToHostException` and `Failed to renew lease` (326). This is a **ResourceManager / network outage** with a cascading retry storm (≈33 errors/min from 18:06), the clearest RCA story in the set. |
| **OpenSSH** | 09:12 and 11:04 (per min) | 115 each | **Brute-force bursts**: 95 auth failures in one minute at 09:12; sustained 80–115/min from 10:55 to 11:04 from a small set of IPs (`Invalid user`, `Failed password for root`, `POSSIBLE BREAK-IN ATTEMPT`). |
| **BGL** | 2005-07-09 (day) | 185 | Labelled alert bursts: **2005-06-14 has 128 FATAL/ERROR in one day** (KERNDTLB/KERNSTOR); further spikes on 06-14, 12-01, 07-13, 11-03. |
| **Zookeeper** | 2015-07-29 (day) | 1,523 | 76% of the sample falls on one day of **quorum connection churn** (`Connection broken for id`, `Interrupting SendWorker`, 12× `Unexpected exception causing shutdown`). This points to a leader-election / network-partition episode. |
| **Apache** | 2005-12-04 06:00 (hour) | 340 | Restart loop: `jk2_init() Found child` with `mod_jk child workerEnv in error state` (90 errors that hour) recurs every few hours. |
| **Mac** | 2000-07-04 23:00 (hour) | 93 | 79 errors in one hour (Cocoa scripting errors, network-route failures after wake). |
| **Linux** | Jul 10 / Jul 17 (day) | 167 / 190 | Jul 10 has 90 auth failures (sshd brute force); Jul 17 is an ftpd connection flood. |
| **Thunderbird** | 20:10 (per min) | 386 | Burst of `gmetad data_thread() got not answer` and DNS resolution failures (47 errors that minute). |
| **HPC** | 2004-01-16 (day) | 73 | Hardware state-change and link-error bursts; ambient temperature up to 37 °C with `psu failure`. |
| **OpenStack** | 00:09 (per min) | 163 | Steady load (116–163/min), no error spike; 41 HTTP 404s and 31 WARNINGs are spread through the 15 minutes. |
| HDFS, Spark, Android, Windows | – | – | Normal-operation traces. Windows is two CBS update sessions (04:30, 02:00) with 224× `CBS_E_MANIFEST_INVALID_ITEM`. |

## 8. Data quality issues

1. **Missing years.** Android, Linux, Mac, OpenSSH and Proxifier timestamps have no year. The script uses the placeholder year 2000, so cross-source time alignment is impossible without assumptions.
2. **No timezone anywhere.** All times are naive local time.
3. **Non-monotonic timestamps.** HPC has 1,113 out-of-order lines (the 2k sample is a random sample sorted by LogId, not time). Apache has 33, HealthApp 8, Linux 3, Zookeeper 2, Mac 1 and Proxifier 1. Sort by parsed `ts` before any windowing.
4. **Missing or unreliable levels.** 8 of 16 sources have no level field. Windows marks everything `Info` even though 250 lines are failures. Spark is all INFO. Linux's "Level" column actually holds the hostname (`combo`). Use keyword/template-based severity instead.
5. **Heterogeneous schemas.** 16 different column sets. The `host` column means different things in different sources (OpenStack `ADDR` is the request context, Zookeeper `Node` is a thread name). They need per-source mapping to a common schema.
6. **2k samples are random slices.** HDFS block traces are mostly incomplete (1.1 events/block vs ~29 in full data). Thunderbird contains no anomalies. BGL is spread thinly over 7 months. HDFS per-block labels (`anomaly_label.csv`) are **not** included; only the full HDFS_v1 download has them.
7. **Embedded escaped characters.** HPC has `\042` (octal quote); Windows has long paths and HRESULT codes; Android has nested braces. Mask these before templating.
8. **No multiline records.** Raw lines = structured rows for all sources, and no Java stack traces are present (Hadoop exceptions are single-line). The full datasets may differ.
9. **High-cardinality template sets.** Mac (341) and Android (166) have many rare templates; a long tail makes rare-template anomaly detection noisy.

## 9. Recommended parsing approach

1. **Per-source regex header parsers** (the 16 formats in §3) → **unified schema**: `system, ts (datetime), level (normalised DEBUG/INFO/WARN/ERROR/FATAL), component, host, pid, content, event_id, template, label`. This is implemented in `scripts/explore_dataset.py` and written to `reports/unified_events.csv` (32,000 rows).
2. **Templates.** Use the provided `EventTemplate` as ground truth for evaluation. For new or unseen logs, run **Drain3** (online, streaming) with masking rules for IPs, UUIDs, `blk_` ids, hex, paths and numbers (the masking regexes are already in the script).
3. **Severity.** Use the native level where trustworthy. Otherwise use template-level severity, assigned once per template by keyword or by an LLM.
4. **Session / trace windows.** Group by correlation ID (HDFS `blk_`, OpenStack `req-`/instance UUID, Hadoop `attempt_`/`container_`, OpenSSH PID). Sources without IDs use sliding time windows (e.g. 1 min / 60 s step) or fixed event-count windows (BGL standard: 6 h or 100 events).
5. **Features.** Template-count vectors per window, error ratio, new-template flag, inter-arrival time, plus numeric metrics extracted by regex (latency, status, sizes, durations, retries).
6. **Normalise time.** Sort by `ts`, impute years for yearless sources, and store everything as UTC-naive with a source-level note.

## 10. Ideas for next milestones

- **Anomaly detection.**
  - Unsupervised baselines on template-count windows: Isolation Forest, PCA (HDFS classic), and invariant mining.
  - Sequence models (DeepLog-style LSTM or n-gram next-template prediction) on HDFS/OpenStack sessions.
  - Use BGL labels (7.15% anomalous) for precision/recall evaluation.
  - Metric anomalies: OpenStack latency (p95 0.38 s → alert at > 0.6 s), HTTP 404 bursts, Hadoop retry counter, HPC temperature.
  - Security: OpenSSH/Linux brute-force detection (failed auths per IP per minute).
- **RCA with an LLM/RAG agent.**
  - Index templates, windows and per-source READMEs in a vector store; the `hackathon-kit/rag_agent_template` can be the base.
  - On an anomaly, retrieve surrounding windows, correlated IDs and first-occurring error templates, then ask the LLM for root cause, impact and remediation.
  - Demo incidents: **Hadoop RM outage → retry storm**, **Zookeeper quorum churn**, **BGL KERNDTLB bursts**, **OpenSSH brute force**.
  - Ground the answer by citing log lines (LineId).
- **Dashboard (Streamlit, e.g. extend `anomaly_template/app.py`).**
  - Pages: source selector; events/errors over time with spike markers; level mix; top templates and new templates; metric panels (latency, status codes); trace view per correlation ID; anomaly list with an "Explain (LLM)" button.
- **Quick wins.**
  - Download full HDFS_v1 (with block labels) or the full BGL for proper training and evaluation, if time and network allow.
  - Cache `unified_events.csv` as Parquet.

---

**Reproduce:**
```powershell
.\hackathon-kit\.venv\Scripts\python.exe scripts\explore_dataset.py dataset\loghub reports
```
Outputs in `reports/`: `exploration_stats.json` (all per-source stats), `summary_per_system.csv`, `inventory.csv`, `unified_events.csv`, and charts (`levels_per_system.png`, `error_rate_per_system.png`, `templates_per_system.png`, `timelines.png`, `labels_bgl_thunderbird.png`, `openstack_latency.png`).
