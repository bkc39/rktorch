#hasheq((command
         .
         "EPOCHS=5 nix develop .#cuda --command racket scripts/dcgan-results.rkt")
        (commit . "6da03edcbb13")
        (data . "MNIST: 60000 train")
        (date . "2026-12-28")
        (device . "cuda")
        (epochs
         .
         ((1 0.3833 2.5969 3.674 6.1693)
          (2 0.2531 2.666 55.859 10.1378)
          (3 0.2396 2.9336 2.4798 9.3161)
          (4 0.2642 2.9018 7.7185 9.0438)
          (5 0.3461 2.6903 3.9934 9.4375)))
        (hardware . "NVIDIA GeForce RTX 3090 Ti")
        (model
         .
         "generator and discriminator for 28x28 digits, from 100 latents")
        (seconds . 61.7)
        (torch . "2.14.0"))
