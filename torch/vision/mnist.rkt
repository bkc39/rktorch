#lang racket/base

(require (only-in file/gunzip gunzip-through-ports)
         (only-in racket/contract/base -> or/c)
         (only-in racket/file file->bytes)
         (only-in racket/match match-define)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in "../main.rkt" div reshape tensor to-dtype)
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "../private/download.rkt"
                  [download-cached fetch-cached] published-file-check)
         (only-in "../private/util.rkt" cache-dir))

(provide read-idx
         idx->images
         idx->labels
         load-mnist-fixture
         load-mnist)

(define (read-idx bs)
  (unless (and (>= (bytes-length bs) 4)
               (zero? (bytes-ref bs 0))
               (zero? (bytes-ref bs 1))
               (= 8 (bytes-ref bs 2)))
    (error 'read-idx "not a uint8 IDX buffer"))
  (define ndim (bytes-ref bs 3))
  (define dims
    (for/list ([i (in-range ndim)])
      (integer-bytes->integer bs #t #t (+ 4 (* i 4)) (+ 8 (* i 4)))))
  (values dims (subbytes bs (+ 4 (* ndim 4)))))

(define (idx->images bs)
  (define-values (dims data) (read-idx bs))
  (apply reshape (div (to-dtype (tensor data) 'float32) 255.0)
         (list (car dims) 1 (cadr dims) (caddr dims))))

(define (idx->labels bs)
  (define-values (_dims data) (read-idx bs))
  (to-dtype (tensor data) 'int64))

(define-runtime-path images-fixture "fixtures/mnist-256-images-idx3-ubyte")
(define-runtime-path labels-fixture "fixtures/mnist-256-labels-idx1-ubyte")

(define (load-mnist-fixture)
  (values (idx->images (file->bytes images-fixture))
          (idx->labels (file->bytes labels-fixture))))

;; the mirror torchvision uses (yann.lecun.com is gone)
(define mnist-mirror "https://ossci-datasets.s3.amazonaws.com/mnist/")

(define archives
  '(("train-images-idx3-ubyte.gz" 9912422
     "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609")
    ("train-labels-idx1-ubyte.gz" 28881
     "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c")
    ("t10k-images-idx3-ubyte.gz" 1648877
     "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6")
    ("t10k-labels-idx1-ubyte.gz" 4542
     "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6")))

(define (mnist-cache-dir)
  (cache-dir "RKTORCH_MNIST_DIR" "mnist"))

(define/contract-out (download-cached name)
  (-> (apply or/c (map car archives)) bytes?)
  (match-define (list _ size sha256) (assoc name archives))
  (define url (string-append mnist-mirror name))
  (define archive
    (fetch-cached 'download-cached (mnist-cache-dir) name url
                  #:valid? (published-file-check 'download-cached url size sha256)))
  (define out (open-output-bytes))
  (gunzip-through-ports (open-input-bytes (file->bytes archive)) out)
  (get-output-bytes out))

(define (load-mnist [split 'train])
  (define prefix (if (eq? split 'test) "t10k" "train"))
  (values
   (idx->images (download-cached (string-append prefix "-images-idx3-ubyte.gz")))
   (idx->labels (download-cached (string-append prefix "-labels-idx1-ubyte.gz")))))
