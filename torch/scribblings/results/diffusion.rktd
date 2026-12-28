#hasheq((command
         .
         "EPOCHS=10 nix develop .#cuda --command racket scripts/diffusion-results.rkt")
        (commit . "b7c886038ff2")
        (data . "CIFAR-10: 50000 train, 1024 of 10000 test")
        (date . "2026-12-28")
        (device . "cuda")
        (epochs
         .
         ((1 0.06996 0.0402 114.9)
          (2 0.04159 0.03498 109.7)
          (3 0.03764 0.03306 113.3)
          (4 0.03571 0.03209 112.0)
          (5 0.0347 0.03147 120.4)
          (6 0.03398 0.03103 119.8)
          (7 0.03329 0.03071 118.5)
          (8 0.03305 0.03043 117.2)
          (9 0.03336 0.03022 119.9)
          (10 0.03277 0.03003 117.2)))
        (hardware . "NVIDIA GeForce RTX 3090 Ti")
        (model
         .
         "class-conditional DDPM UNet for 32x32 images, base width 128")
        (racket-version . "9.3")
        (seconds . 1189.7)
        (torch . "2.14.0"))
