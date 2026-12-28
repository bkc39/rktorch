#hasheq((command
         .
         "EPOCHS=5 nix develop .#cuda --command racket scripts/dcgan-results.rkt")
        (commit . "2955baf184bf")
        (data . "MNIST: 60000 train")
        (date . "2026-12-27")
        (device . "cuda")
        (epochs
         .
         ((1 0.3785 2.5976 6.2976 4.4332)
          (2 0.2501 2.6806 9.174 33.8131)
          (3 0.2377 2.9599 7.3481 2.8212)
          (4 0.259 2.957 9.1341 4.6472)
          (5 0.311 2.779 8.3944 3.9871)))
        (hardware . "NVIDIA GeForce RTX 3090 Ti")
        (model
         .
         "generator and discriminator for 28x28 digits, from 100 latents")
        (seconds . 89.4)
        (torch . "2.14.0"))
