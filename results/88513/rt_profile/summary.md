# Real-time profile (one CPU node)

Window: 39.4 s of lecture; threads 9

| stage | seconds | RTF | note |
|---|---|---|---|
| asr_small | 5.4 | 0.137 | 6 segments |
| asr_medium | 13.82 | 0.35 | 6 segments |
| asr_large-v3 | 25.68 | 0.651 | 6 segments |
| mt_nllb600m | 14.5 | 0.368 | 7 sentences, one at a time |
| tts_mms_hin | 12.84 | 0.325 | 44.4 s of speech made |
| p1_plan_window | 6.79 | 0.172 | optimal; slide detection 6.78 s |
| p6_room_match | 0.68 | 0.017 | estimate from the preceding minute + apply |
| p5_slide_rewrite | 5.3 | 0.134 | 3 slide states |

RTF of everything except ASR: 1.016
Total RTF by ASR model: {'asr_small': 1.153, 'asr_medium': 1.366, 'asr_large-v3': 1.667}
Full-lecture P1 plan: {'seconds': 0.44, 'lecture_s': 481.0, 'lines': 92, 'status': 'optimal'}
