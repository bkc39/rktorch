#hasheq((lightning . "2.6.5")
        (early-stopping
    .
    #hasheq(
     (a-negative-best
      . #hasheq((scores . (-0.0001 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((patience . 1))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 1) ("best_score" . -9.999999747378752e-05) ("patience" . 1) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: -0.000. Signaling Trainer to stop.")))))
     (a-reset-count
      . #hasheq((scores . (0.5 0.6 0.4 0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 6))) (options . #hasheq((patience . 2))) (epoch . 5) (step . 10) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 4) ("best_score" . 0.4000000059604645) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.400. Signaling Trainer to stop.")))))
     (a-small-and-a-large-score
      . #hasheq((scores . (12345678.0 1e-05 2.0)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq((patience . 1))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 9.999999747378752e-06) ("patience" . 1) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: 0.000. Signaling Trainer to stop.")))))
     (always-improving
      . #hasheq((scores . (0.5 0.4 0.3 0.2)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq()) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . 0.20000000298023224) ("patience" . 3) ("stopping_reason" . 0) ("stopping_reason_message" . #f)))))
     (divergence-threshold
      . #hasheq((scores . (0.5 1.0 2.0 0.1)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((divergence-threshold . 1.0))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 3) ("stopping_reason" . 2) ("stopping_reason_message" . "Divergence threshold reached: score = 2.0 < 1.0. Signaling Trainer to stop.")))))
     (divergence-threshold-max
      . #hasheq((scores . (0.5 0.25 0.125)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq((divergence-threshold . 0.25) (mode . max))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 3) ("stopping_reason" . 2) ("stopping_reason_message" . "Divergence threshold reached: score = 0.125 > 0.25. Signaling Trainer to stop.")))))
     (every-second-epoch
      . #hasheq((scores . (0.5 0.6 0.7)) (dtype . float32) (fit . #hasheq((max-epochs . 6) (check-val-every-n-epoch . 2))) (options . #hasheq((patience . 1))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 3) ("best_score" . 0.5) ("patience" . 1) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: 0.500. Signaling Trainer to stop.")))))
     (half-epoch-validation
      . #hasheq((scores . (0.5 0.6 0.7 0.8)) (dtype . float32) (fit . #hasheq((max-epochs . 2) (val-check-interval . 0.5))) (options . #hasheq((patience . 2))) (epoch . 2) (step . 3) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 1) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop.")))))
     (inf-max-unchecked
      . #hasheq((scores . (0.5 +inf.0 +inf.0 1.0)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((check-finite? . #f) (mode . max) (patience . 2))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 3) ("best_score" . +inf.0) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: inf. Signaling Trainer to stop.")))))
     (max
      . #hasheq((scores . (0.5 0.6 0.55 0.4 0.9)) (dtype . float32) (fit . #hasheq((max-epochs . 5))) (options . #hasheq((mode . max) (patience . 2))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 3) ("best_score" . 0.6000000238418579) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.600. Signaling Trainer to stop.")))))
     (min-delta
      . #hasheq((scores . (0.5 0.45 0.35 0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((min-delta . 0.1) (patience . 2))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.3499999940395355) ("patience" . 2) ("stopping_reason" . 0) ("stopping_reason_message" . #f)))))
     (missing
      . #hasheq((scores . (#f #f)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq()) (raises . #t)))
     (missing-unstrict
      . #hasheq((scores . (#f #f)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((strict? . #f))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . +inf.0) ("patience" . 3) ("stopping_reason" . 0) ("stopping_reason_message" . #f)))))
     (nan
      . #hasheq((scores . (0.5 +nan.0 0.4)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq()) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 1) ("best_score" . 0.5) ("patience" . 3) ("stopping_reason" . 4) ("stopping_reason_message" . "Monitored metric score = nan is not finite. Previous best value was 0.500. Signaling Trainer to stop.")))))
     (nan-first
      . #hasheq((scores . (+nan.0 0.4)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq()) (epoch . 1) (step . 2) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . +inf.0) ("patience" . 3) ("stopping_reason" . 4) ("stopping_reason_message" . "Monitored metric score = nan is not finite. Previous best value was inf. Signaling Trainer to stop.")))))
     (nan-unchecked
      . #hasheq((scores . (0.5 +nan.0 0.4 +nan.0 +nan.0)) (dtype . float32) (fit . #hasheq((max-epochs . 5))) (options . #hasheq((check-finite? . #f) (patience . 2))) (epoch . 5) (step . 10) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 4) ("best_score" . 0.4000000059604645) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.400. Signaling Trainer to stop.")))))
     (patience-0
      . #hasheq((scores . (0.5 0.4 0.4 0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((patience . 0))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 0.4000000059604645) ("patience" . 0) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: 0.400. Signaling Trainer to stop.")))))
     (patience-1
      . #hasheq((scores . (0.5 0.4 0.45 0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((patience . 1))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 0.4000000059604645) ("patience" . 1) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: 0.400. Signaling Trainer to stop.")))))
     (patience-3
      . #hasheq((scores . (0.5 0.4 0.45 0.46 0.47 0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 6))) (options . #hasheq()) (epoch . 5) (step . 10) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 3) ("stopped_epoch" . 4) ("best_score" . 0.4000000059604645) ("patience" . 3) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 3 records. Best score: 0.400. Signaling Trainer to stop.")))))
     (patience-runs-out-on-the-last-check
      . #hasheq((scores . (0.5 0.6 0.7)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq((patience . 2))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop.")))))
     (stale
      . #hasheq((scores . (0.5 #f #f)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq((patience . 1))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 1) ("best_score" . 0.5) ("patience" . 1) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 1 records. Best score: 0.500. Signaling Trainer to stop.")))))
     (stopping-threshold
      . #hasheq((scores . (0.5 0.25 0.125 0.1)) (dtype . float32) (fit . #hasheq((max-epochs . 4))) (options . #hasheq((stopping-threshold . 0.25))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 2) ("best_score" . 0.25) ("patience" . 3) ("stopping_reason" . 1) ("stopping_reason_message" . "Stopping threshold reached: score = 0.125 < 0.25. Signaling Trainer to stop.")))))
     (stopping-threshold-max
      . #hasheq((scores . (0.5 0.75 0.9)) (dtype . float32) (fit . #hasheq((max-epochs . 3))) (options . #hasheq((stopping-threshold . 0.5) (mode . max))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 1) ("best_score" . 0.5) ("patience" . 3) ("stopping_reason" . 1) ("stopping_reason_message" . "Stopping threshold reached: score = 0.75 > 0.5. Signaling Trainer to stop.")))))
     (the-stopping-threshold-comes-first
      . #hasheq((scores . (0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 1))) (options . #hasheq((stopping-threshold . 0.5) (divergence-threshold . 0.2))) (epoch . 1) (step . 2) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . +inf.0) ("patience" . 3) ("stopping_reason" . 1) ("stopping_reason_message" . "Stopping threshold reached: score = 0.30000001192092896 < 0.5. Signaling Trainer to stop.")))))))
        (early-stopping-arithmetic
    .
    (
     #hasheq((scores . (0.05 0.04)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((min-delta . 0.01) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . 0.03999999910593033) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.05 0.04)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((min-delta . 0.01) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.05) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.07 0.06)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((min-delta . 0.01) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.07000000029802322) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.07 0.06)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((min-delta . 0.01) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . 0.06) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.2)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.10000000149011612) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.2)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.1) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.2 0.3)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . 0.30000001192092896) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.2 0.3)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.2) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.3 0.4)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.30000001192092896) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.3 0.4)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((mode . max) (min-delta . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 0) ("stopped_epoch" . 0) ("best_score" . 0.4) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.5) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.5 0.5)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.5) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.10000000149011612) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.1) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.1) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.10000000149011612) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.1) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.1) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((divergence-threshold . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.10000000149011612) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.1 0.1)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((divergence-threshold . 0.1) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.1) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.7) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.699999988079071) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.7) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.7) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.7) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.699999988079071) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((stopping-threshold . 0.7) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.7) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float32) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((divergence-threshold . 0.7) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.699999988079071) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))
     #hasheq((scores . (0.7 0.7)) (dtype . float64) (fit . #hasheq((max-epochs . 2))) (options . #hasheq((divergence-threshold . 0.7) (mode . max) (patience . 5))) (epoch . 2) (step . 4) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'max'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 0) ("best_score" . 0.7) ("patience" . 5) ("stopping_reason" . 0) ("stopping_reason_message" . #f))))))
        (early-stopping-resumed
    .
    #hasheq(
     (flat
      . #hasheq((first . #hasheq((scores . (0.5 0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 7))) (options . #hasheq((patience . 2))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop."))))) (second . #hasheq((scores . (0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 7))) (options . #hasheq((patience . 2))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 3) ("stopped_epoch" . 3) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 3 records. Best score: 0.500. Signaling Trainer to stop.")))))))
     (improving
      . #hasheq((first . #hasheq((scores . (0.5 0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 8))) (options . #hasheq((patience . 2))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop."))))) (second . #hasheq((scores . (0.4 0.3 0.3 0.2)) (dtype . float32) (fit . #hasheq((max-epochs . 8))) (options . #hasheq((patience . 2))) (epoch . 8) (step . 16) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 1) ("stopped_epoch" . 2) ("best_score" . 0.20000000298023224) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop.")))))))
     (patience
      . #hasheq((first . #hasheq((scores . (0.5 0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 10))) (options . #hasheq((patience . 2))) (epoch . 3) (step . 6) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 2) ("stopped_epoch" . 2) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 2 records. Best score: 0.500. Signaling Trainer to stop."))))) (second . #hasheq((scores . (0.5 0.5 0.5 0.5 0.5 0.5)) (dtype . float32) (fit . #hasheq((max-epochs . 10))) (options . #hasheq((patience . 5))) (epoch . 4) (step . 8) (state-key . "EarlyStopping{'monitor': 'score', 'mode': 'min'}") (state . #hash(("wait_count" . 3) ("stopped_epoch" . 3) ("best_score" . 0.5) ("patience" . 2) ("stopping_reason" . 3) ("stopping_reason_message" . "Monitored metric score did not improve in the last 3 records. Best score: 0.500. Signaling Trainer to stop.")))))))))
        (timer
    .
    (
     #hasheq((duration . 0) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 0) (step . 0) (elapsed . 0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 1) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 1) (elapsed . 1.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 2.5) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 3) (elapsed . 3.0) (remaining . -0.5) (state-key . "Timer"))
     #hasheq((duration . 4) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 5) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 5) (elapsed . 5.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . "00:00:00:06") (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 6) (elapsed . 6.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 12) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . "01:00:00:00") (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . 86388.0) (state-key . "Timer"))
     #hasheq((duration . #f) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . #f) (state-key . "Timer"))
     #hasheq((duration . 0) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 0) (step . 0) (elapsed . 0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 1) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . -3.0) (state-key . "Timer"))
     #hasheq((duration . 2.5) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . -1.5) (state-key . "Timer"))
     #hasheq((duration . 4) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 5) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 8) (elapsed . 8.0) (remaining . -3.0) (state-key . "Timer"))
     #hasheq((duration . "00:00:00:06") (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 8) (elapsed . 8.0) (remaining . -2.0) (state-key . "Timer"))
     #hasheq((duration . 12) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . "01:00:00:00") (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . 86388.0) (state-key . "Timer"))
     #hasheq((duration . #f) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 3) (step . 12) (elapsed . 12.0) (remaining . #f) (state-key . "Timer"))
     #hasheq((duration . 1) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 2) (validation . 0) (sanity . 0) (epoch . 1) (step . 0) (elapsed . 1.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 3) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 2) (validation . 0) (sanity . 0) (epoch . 1) (step . 1) (elapsed . 3.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 4) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 2) (validation . 0) (sanity . 0) (epoch . 1) (step . 2) (elapsed . 4.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 4) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 1) (step . 4) (elapsed . 7.0) (remaining . -3.0) (state-key . "Timer"))
     #hasheq((duration . 7) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 2) (step . 5) (elapsed . 11.0) (remaining . -4.0) (state-key . "Timer"))
     #hasheq((duration . 12) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 3) (step . 9) (elapsed . 18.0) (remaining . -6.0) (state-key . "Timer"))
     #hasheq((duration . 100) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 3) (step . 12) (elapsed . 21.0) (remaining . 79.0) (state-key . "Timer"))
     #hasheq((duration . 4) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 1) (step . 4) (elapsed . 7.0) (remaining . -3.0) (state-key . "Timer"))
     #hasheq((duration . 7) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 1) (step . 4) (elapsed . 7.0) (remaining . 0.0) (state-key . "Timer"))
     #hasheq((duration . 12) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 2) (step . 8) (elapsed . 14.0) (remaining . -2.0) (state-key . "Timer"))
     #hasheq((duration . 100) (interval . epoch) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 3) (sanity . 1) (epoch . 3) (step . 12) (elapsed . 21.0) (remaining . 79.0) (state-key . "Timer"))))
        (timer-resumed
    .
    #hasheq(
     (carried
      . #hasheq((first . #hasheq((duration . 6) (interval . step) (batches . 4) (max-epochs . 1) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . 2.0) (state-key . "Timer"))) (second . #hasheq((duration . 6) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 6) (elapsed . 6.0) (remaining . 0.0) (state-key . "Timer")))))
     (carried-epoch
      . #hasheq((first . #hasheq((duration . 6) (interval . step) (batches . 4) (max-epochs . 1) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . 2.0) (state-key . "Timer"))) (second . #hasheq((duration . 6) (interval . epoch) (batches . 4) (max-epochs . 5) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 2) (step . 8) (elapsed . 8.0) (remaining . -2.0) (state-key . "Timer")))))
     (spent
      . #hasheq((first . #hasheq((duration . 4) (interval . step) (batches . 4) (max-epochs . 1) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 1) (step . 4) (elapsed . 4.0) (remaining . 0.0) (state-key . "Timer"))) (second . #hasheq((duration . 4) (interval . step) (batches . 4) (max-epochs . 3) (accumulate . 1) (validation . 0) (sanity . 0) (epoch . 0) (step . 4) (elapsed . 4.0) (remaining . 0.0) (state-key . "Timer")))))))
        (spike
    .
    (
     #hasheq((losses . (1.0 1.0 2.9 1.0)) (options . #hasheq()) (spike . #f))
     #hasheq((losses . (1.0 1.0 3.1 1.0)) (options . #hasheq()) (spike . 2))
     #hasheq((losses . (1.0 3.0)) (options . #hasheq()) (spike . 1))
     #hasheq((losses . (1.0 1.0 +nan.0 1.0)) (options . #hasheq()) (spike . 2))
     #hasheq((losses . (1.0 +inf.0)) (options . #hasheq()) (spike . 1))
     #hasheq((losses . (1.0 -inf.0)) (options . #hasheq()) (spike . 1))
     #hasheq((losses . (1.0 +nan.0 5.0)) (options . #hasheq((check-finite? . #f))) (spike . 2))
     #hasheq((losses . (1.0 -inf.0 5.0)) (options . #hasheq((check-finite? . #f))) (spike . 2))
     #hasheq((losses . (1.0 +inf.0)) (options . #hasheq((check-finite? . #f))) (spike . 1))
     #hasheq((losses . (1.0 +nan.0)) (options . #hasheq((check-finite? . #f) (rtol . #f))) (spike . 1))
     #hasheq((losses . (8.0 4.0 2.0 1.0 0.5)) (options . #hasheq()) (spike . #f))
     #hasheq((losses . (8.0 1.0 5.0 20.0)) (options . #hasheq()) (spike . 3))
     #hasheq((losses . (10.0 1.0 9.0 30.0)) (options . #hasheq((rtol . 0.5))) (spike . 2))
     #hasheq((losses . (1.0 2.0 0.1 -2.0)) (options . #hasheq((mode . max))) (spike . 3))
     #hasheq((losses . (1.0 1.5 -0.4 -1.5)) (options . #hasheq((mode . max) (rtol . 1.0))) (spike . 2))
     #hasheq((losses . (1.0 1.25 1.5 4.0)) (options . #hasheq((atol . 2.0))) (spike . 3))
     #hasheq((losses . (1.0 1.25 1.5 4.0)) (options . #hasheq((atol . 2.0) (rtol . #f))) (spike . 3))
     #hasheq((losses . (1.0 3.0)) (options . #hasheq((atol . 2.0) (rtol . #f))) (spike . 1))
     #hasheq((losses . (0.1 0.4 5.0)) (options . #hasheq((atol . 1.0))) (spike . 2))
     #hasheq((losses . (1.0 1.0 1.1)) (options . #hasheq((rtol . #f))) (spike . 2))
     #hasheq((losses . (1.0 0.5 0.5 2.0)) (options . #hasheq((rtol . 0.0))) (spike . 3))
     #hasheq((losses . (1.0 50.0 50.0 50.0 500.0)) (options . #hasheq((warmup . 3))) (spike . 4))
     #hasheq((losses . (1.0 9.0)) (options . #hasheq((warmup . 0))) (spike . 1))
     #hasheq((losses . (1.0 2.0 4.0 8.0 16.0 48.0)) (options . #hasheq((window . 1))) (spike . 5))
     #hasheq((losses . (1.0 2.0 4.0 8.0 16.0 48.0)) (options . #hasheq((window . 2))) (spike . 5))
     #hasheq((losses . (1.0 2.0 4.0 8.0 16.0 48.0)) (options . #hasheq((window . 3))) (spike . 3))
     #hasheq((losses . (-1.0 -0.5 1.0 3.0)) (options . #hasheq()) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.2)) (options . #hasheq((rtol . 1.0))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.2)) (options . #hasheq((rtol . 2.0))) (spike . #f))
     #hasheq((losses . (0.1 0.1 0.2)) (options . #hasheq((rtol . #f) (atol . 0.1))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.2)) (options . #hasheq((rtol . #f) (atol . 0.7))) (spike . #f))
     #hasheq((losses . (0.1 0.1 0.2)) (options . #hasheq((rtol . 0.7))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.3)) (options . #hasheq((rtol . 1.0))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.3)) (options . #hasheq((rtol . 2.0))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.3)) (options . #hasheq((rtol . #f) (atol . 0.1))) (spike . 2))
     #hasheq((losses . (0.1 0.1 0.3)) (options . #hasheq((rtol . #f) (atol . 0.7))) (spike . #f))
     #hasheq((losses . (0.1 0.1 0.3)) (options . #hasheq((rtol . 0.7))) (spike . 2))
     #hasheq((losses . (0.2 0.2 0.6)) (options . #hasheq((rtol . 1.0))) (spike . 2))
     #hasheq((losses . (0.2 0.2 0.6)) (options . #hasheq((rtol . 2.0))) (spike . 2))
     #hasheq((losses . (0.2 0.2 0.6)) (options . #hasheq((rtol . #f) (atol . 0.1))) (spike . 2))
     #hasheq((losses . (0.2 0.2 0.6)) (options . #hasheq((rtol . #f) (atol . 0.7))) (spike . #f))
     #hasheq((losses . (0.2 0.2 0.6)) (options . #hasheq((rtol . 0.7))) (spike . 2))
     #hasheq((losses . (0.7 0.7 1.4)) (options . #hasheq((rtol . 1.0))) (spike . 2))
     #hasheq((losses . (0.7 0.7 1.4)) (options . #hasheq((rtol . 2.0))) (spike . #f))
     #hasheq((losses . (0.7 0.7 1.4)) (options . #hasheq((rtol . #f) (atol . 0.1))) (spike . 2))
     #hasheq((losses . (0.7 0.7 1.4)) (options . #hasheq((rtol . #f) (atol . 0.7))) (spike . 2))
     #hasheq((losses . (0.7 0.7 1.4)) (options . #hasheq((rtol . 0.7))) (spike . 2))
     #hasheq((losses . (0.3 0.3 0.9)) (options . #hasheq((rtol . 1.0))) (spike . 2))
     #hasheq((losses . (0.3 0.3 0.9)) (options . #hasheq((rtol . 2.0))) (spike . #f))
     #hasheq((losses . (0.3 0.3 0.9)) (options . #hasheq((rtol . #f) (atol . 0.1))) (spike . 2))
     #hasheq((losses . (0.3 0.3 0.9)) (options . #hasheq((rtol . #f) (atol . 0.7))) (spike . #f))
     #hasheq((losses . (0.3 0.3 0.9)) (options . #hasheq((rtol . 0.7))) (spike . 2))))
        (nothing-left
    .
    #hasheq(
     (at-max-epochs
      . (on-fit-start on-fit-end))
     (at-max-steps
      . (on-fit-start on-fit-end))
     (spent-timer
      . (on-fit-start on-fit-end))
     (stopped-in-on-fit-start
      . (on-fit-start on-fit-end)))))
