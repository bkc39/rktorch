#hash(("a/last.ckpt"
       .
       #hash(("ModelCheckpoint{'monitor': 'score', 'mode': 'max', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}"
              .
              #hash(("best_k_models"
                     .
                     #hash(("<dir>/a/epoch=1-step=6.ckpt" . 4.0)
                           ("<dir>/a/epoch=3-step=12.ckpt" . 3.0)))
                    ("best_k_models_order"
                     .
                     ("<dir>/a/epoch=1-step=6.ckpt"
                      "<dir>/a/epoch=3-step=12.ckpt"))
                    ("best_model_path" . "<dir>/a/epoch=1-step=6.ckpt")
                    ("best_model_score" . 4.0)
                    ("current_score" . 3.0)
                    ("defer_save_until_validation" . #f)
                    ("dirpath" . "<dir>/a")
                    ("kth_best_model_path" . "<dir>/a/epoch=3-step=12.ckpt")
                    ("kth_value" . 3.0)
                    ("last_global_step_saved" . 12)
                    ("last_model_path" . "<dir>/a/last.ckpt")
                    ("monitor" . "score")))
             ("ModelCheckpoint{'monitor': None, 'mode': 'min', 'every_n_train_steps': 5, 'every_n_epochs': 0, 'train_time_interval': None}"
              .
              #hash(("best_k_models" . #hash())
                    ("best_k_models_order" . ())
                    ("best_model_path" . "<dir>/b/epoch=3-step=10.ckpt")
                    ("best_model_score" . #f)
                    ("current_score" . #f)
                    ("defer_save_until_validation" . #f)
                    ("dirpath" . "<dir>/b")
                    ("kth_best_model_path" . "")
                    ("kth_value" . +inf.0)
                    ("last_global_step_saved" . 10)
                    ("last_model_path" . "")
                    ("monitor" . #f)))))
      ("b/epoch=3-step=10.ckpt"
       .
       #hash(("ModelCheckpoint{'monitor': 'score', 'mode': 'max', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}"
              .
              #hash(("best_k_models"
                     .
                     #hash(("<dir>/a/epoch=0-step=3.ckpt" . 2.0)
                           ("<dir>/a/epoch=1-step=6.ckpt" . 4.0)))
                    ("best_k_models_order"
                     .
                     ("<dir>/a/epoch=0-step=3.ckpt"
                      "<dir>/a/epoch=1-step=6.ckpt"))
                    ("best_model_path" . "<dir>/a/epoch=1-step=6.ckpt")
                    ("best_model_score" . 4.0)
                    ("current_score" . 4.0)
                    ("defer_save_until_validation" . #f)
                    ("dirpath" . "<dir>/a")
                    ("kth_best_model_path" . "<dir>/a/epoch=0-step=3.ckpt")
                    ("kth_value" . 2.0)
                    ("last_global_step_saved" . 6)
                    ("last_model_path" . "<dir>/a/last.ckpt")
                    ("monitor" . "score")))
             ("ModelCheckpoint{'monitor': None, 'mode': 'min', 'every_n_train_steps': 5, 'every_n_epochs': 0, 'train_time_interval': None}"
              .
              #hash(("best_k_models" . #hash())
                    ("best_k_models_order" . ())
                    ("best_model_path" . "<dir>/b/epoch=3-step=10.ckpt")
                    ("best_model_score" . #f)
                    ("current_score" . #f)
                    ("defer_save_until_validation" . #f)
                    ("dirpath" . "<dir>/b")
                    ("kth_best_model_path" . "")
                    ("kth_value" . +inf.0)
                    ("last_global_step_saved" . 10)
                    ("last_model_path" . "")
                    ("monitor" . #f))))))
