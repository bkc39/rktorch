#lang racket/base

(module+ test
  (require (only-in ffi/unsafe ffi-lib?)
           (only-in racket/file display-lines-to-file file->value make-directory* write-to-file)
           (only-in racket/match match match-define)
           (only-in racket/place dynamic-place)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-contains?)
           rackunit
           (only-in (submod "../foreign/raw/native-library.rkt" checked)
                    abi-stamp-problem bindings-abi-stamp log-cpu-fallback open-native-library)
           (only-in (submod "../foreign/raw/native-location.rkt" checked)
                    native-library-directory native-library-load-failure-message
                    native-library-path native-library-problem platform-package
                    shim-file-name shim-package)
           (only-in (submod "../foreign/raw/cuda-package.rkt" checked) preload-files)
           (only-in (submod "../foreign/raw/cuda-probe.rkt" checked)
                    cuda-driver-state driver-state? probe-driver)
           (only-in (submod "../foreign/raw/process-wide.rkt" checked)
                    once-per-process run-once-per-process)
           (only-in "../foreign/raw/cuda-driver.rkt" driver-state find-driver)
           (only-in "../foreign/raw/cuda-loader.rkt" preload-libraries)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/native-layout.rkt" touch! with-native-layout))

  (define linux (string->path "x86_64-linux"))
  (define natipkg (string->path "x86_64-linux-natipkg"))
  (define arm-linux (string->path "aarch64-linux"))
  (define shim (shim-file-name))

  (define usable '(driver 13020 ((8 6)) #f))
  (define preloads '(("torch-native-cuda-libs" "libcublas.so.13")
                     ("torch-native-cudnn" "libcudnn.so.9")))

  (define (install-cpu! collects)
    (touch! (build-path collects "torch-native") shim))

  (define (install-shim! collects)
    (touch! (build-path collects "torch-native-cuda") shim))

  (define (write-manifest! collects datum)
    (write-to-file datum (build-path collects "torch-native-cuda" "preload.rktd")
                   #:exists 'truncate))

  (define (install-cuda! collects)
    (install-shim! collects)
    (write-manifest! collects preloads)
    (for ([entry (in-list preloads)])
      (match-define (list collection file) entry)
      (touch! (build-path collects collection) file)))

  (define (collection-directory collects name)
    (path->directory-path (build-path collects name)))

  (define (unprobed) (error 'test "the driver was probed"))

  (define (selection staged state #:platform [platform linux])
    (define said #f)
    (define path
      (native-library-path #:staged staged #:platform platform #:probe (lambda () state)
                           #:note-fallback (lambda (reason) (set! said reason))))
    (define-values (directory _name _dir?) (split-path path))
    (values directory said))

  (define (check-selected staged state directory reason #:platform [platform linux])
    (define-values (selected said) (selection staged state #:platform platform))
    (check-equal? selected directory)
    (if reason
        (check-regexp-match reason said)
        (check-false said)))

  (test-case "with no CUDA package, the driver is not probed"
    (with-native-layout (staged collects)
      (install-cpu! collects)
      (check-equal? (native-library-directory #:staged staged #:platform linux #:probe unprobed)
                    (collection-directory collects "torch-native"))))

  (test-case "a staged shim wins over the CUDA package, unprobed"
    (with-native-layout (staged collects)
      (touch! staged shim)
      (install-cuda! collects)
      (check-equal? (native-library-directory #:staged staged #:platform linux #:probe unprobed)
                    (simplify-path staged))))

  (for ([platform (in-list (list linux natipkg))])
    (test-case (format "a usable driver selects the CUDA package on ~a" platform)
      (with-native-layout (staged collects)
        (install-cpu! collects)
        (install-cuda! collects)
        (check-selected staged usable (collection-directory collects "torch-native-cuda") #f
                        #:platform platform))))

  (test-case "a platform with no CUDA package never probes"
    (with-native-layout (staged collects)
      (install-cpu! collects)
      (install-cuda! collects)
      (check-equal? (native-library-directory #:staged staged #:platform arm-linux
                                              #:probe unprobed)
                    (collection-directory collects "torch-native"))))

  (define fallbacks
    '(("no driver" none #rx"no NVIDIA driver .libcuda[.]so[.]1. was found")
      ("an old driver" (driver 12080 ((8 6)) #f) #rx"CUDA 12[.]8, and CUDA 13[.]0 needs driver 580")
      ("only GPUs older than Turing" (driver 13000 ((6 1) (7 0)) #f)
       #rx"Turing or newer .compute capability 7[.]5.: this machine has 6[.]1, 7[.]0")
      ("no GPU" (error 100) #rx"shows no GPU")
      ("a driver with an empty device list" (driver 13000 () #f) #rx"shows no GPU")
      ("mismatched driver parts" (error 803) #rx"error 803.: reboot")
      ("another error" (error 999) #rx"answered with error 999")
      ("a driver that hangs" (timeout 20) #rx"did not answer within 20 s")
      ("a driver that crashes" crashed #rx"crashed")
      ("an answer that is not one" unreadable #rx"answer could not be read")))

  (for ([f (in-list fallbacks)])
    (match-define (list name state reason) f)
    (test-case (format "~a falls back to the CPU package, saying why" name)
      (with-native-layout (staged collects)
        (install-cpu! collects)
        (install-cuda! collects)
        (define cpu (collection-directory collects "torch-native"))
        (check-selected staged state cpu reason)
        (define-values (_directory said) (selection staged state))
        (check-false (string-contains? said "\n"))))
    (test-case (format "~a with no CPU package raises, saying why" name)
      (with-native-layout (staged collects)
        (install-cuda! collects)
        (define (raised rx)
          (check-exn rx (lambda () (selection staged state))))
        (raised #rx"was not found")
        (raised #rx"torch-cuda-x86_64-linux is installed, but its library cannot be used")
        (raised #rx"raco pkg install torch-x86_64-linux")
        (raised reason)
        (check-false (native-library-directory #:staged staged #:platform linux
                                               #:probe (lambda () state))))))

  (for ([capabilities (in-list '(((7 5)) ((6 1) (8 6)) ((8 6) (6 1)) ((10 0)) ((12 0))))])
    (test-case (format "GPUs of compute capability ~a are usable" capabilities)
      (with-native-layout (staged collects)
        (install-cpu! collects)
        (install-cuda! collects)
        (check-selected staged `(driver 13000 ,capabilities #f)
                        (collection-directory collects "torch-native-cuda") #f))))

  (test-case "hiding the GPUs is named as the reason there is none"
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "CUDA_VISIBLE_DEVICES" "-1")
      (with-native-layout (staged collects)
        (install-cpu! collects)
        (install-cuda! collects)
        (check-selected staged '(error 100) (collection-directory collects "torch-native")
                        #rx"CUDA_VISIBLE_DEVICES is \"-1\""))))

  (test-case "an incomplete CUDA install falls back, naming the file and its package"
    (with-native-layout (staged collects)
      (define cpu (collection-directory collects "torch-native"))
      (install-cpu! collects)
      (install-shim! collects)
      (check-selected staged usable cpu
                      #rx"package torch-cuda-x86_64-linux has no preload[.]rktd")
      (write-manifest! collects preloads)
      (check-selected staged usable cpu
                      #rx"package torch-cuda-libs-x86_64-linux has no libcublas[.]so[.]13")
      (touch! (build-path collects "torch-native-cuda-libs") "libcublas.so.13")
      (check-selected staged usable cpu
                      #rx"package torch-cudnn-x86_64-linux has no libcudnn[.]so[.]9")
      (write-manifest! collects '(("elsewhere" "libx.so")))
      (check-selected staged usable cpu #rx"collection elsewhere has no libx[.]so")))

  (test-case "a CUDA collection with no shim is an incomplete install, with a CPU package or not"
    (with-native-layout (staged collects)
      (define said (string-append "package torch-cuda-x86_64-linux has no " shim))
      (install-cuda! collects)
      (delete-file (build-path collects "torch-native-cuda" shim))
      (check-exn (regexp (string-append "was not found.*" (regexp-quote said)))
                 (lambda () (selection staged usable)))
      (check-regexp-match (regexp-quote said)
                          (native-library-problem #:staged staged #:platform linux))
      (install-cpu! collects)
      (check-false (native-library-problem #:staged staged #:platform linux))
      (check-selected staged usable (collection-directory collects "torch-native")
                      (regexp-quote said))))

  (define-runtime-path shipped-manifest "../../pkgs/torch-cuda-x86_64-linux/preload.rktd")

  (when (file-exists? shipped-manifest)
    (test-case "the shipped preload.rktd is well formed, names known packages, and is needed in full"
      (with-native-layout (staged collects)
        (define entries (file->value shipped-manifest))
        (define cpu (collection-directory collects "torch-native"))
        (install-cpu! collects)
        (install-shim! collects)
        (write-manifest! collects entries)
        (for ([entry (in-list entries)])
          (match-define (list collection file) entry)
          (check-selected staged usable cpu
                          (pregexp (string-append "package torch-[\\w-]+ has no "
                                                  (regexp-quote file))))
          (touch! (build-path collects collection) file))
        (check-selected staged usable (collection-directory collects "torch-native-cuda") #f))))

  (define malformed-manifests
    '(("torch-native-cudnn" "libcudnn.so.9")
      not-a-list
      (("torch-native-cudnn"))
      (("torch-native-cudnn" libcudnn.so.9))
      (("torch-native-cudnn" "../libcudnn.so.9"))
      (("torch-native-cudnn" ".."))
      (("../torch-native-cudnn" "libcudnn.so.9"))))

  (define (check-malformed staged)
    (check-exn #rx"preload[.]rktd is malformed: .*Reinstall torch-cuda-x86_64-linux"
               (lambda () (selection staged usable))))

  (test-case "a malformed preload.rktd raises, naming the file"
    (with-native-layout (staged collects)
      (install-cpu! collects)
      (install-cuda! collects)
      (for ([datum (in-list malformed-manifests)])
        (write-manifest! collects datum)
        (check-malformed staged))
      (define manifest (build-path collects "torch-native-cuda" "preload.rktd"))
      (for ([text (in-list '("" "((\"a\" \"b\")" "() ()"))])
        (display-lines-to-file (list text) manifest #:exists 'truncate)
        (check-malformed staged))))

  (test-case "the installer's check neither probes nor complains when only CUDA is installed"
    (with-native-layout (staged collects)
      (install-shim! collects)
      (check-false (native-library-problem #:staged staged #:platform linux))
      (check-regexp-match #rx"was not found"
                          (native-library-problem #:staged staged #:platform arm-linux))))

  (define (opening-order collects driver-directory)
    (define opened '())
    (preload-libraries (preload-files (build-path collects "torch-native-cuda" "preload.rktd"))
                       driver-directory
                       #:open (lambda (file) (set! opened (cons file opened))))
    (reverse opened))

  (test-case "the preloads open by absolute path in the manifest's order"
    (with-native-layout (_staged collects)
      (install-cuda! collects)
      (define (in-collects entry) (apply build-path collects entry))
      (check-equal? (opening-order collects #f) (map in-collects preloads))
      (write-manifest! collects (reverse preloads))
      (check-equal? (opening-order collects #f) (map in-collects (reverse preloads)))))

  (test-case "a driver found by directory opens before the preloads, and its own parts before it"
    (with-native-layout (staged collects)
      (install-cuda! collects)
      (write-manifest! collects '())
      (define driver (build-path staged "libcuda.so.1"))
      (check-equal? (opening-order collects staged) (list driver))
      (define parts '("libdxcore.so" "libnvidia-ml.so.1" "libnvidia-ptxjitcompiler.so.1"))
      (for ([part (in-list parts)])
        (touch! staged part))
      (check-equal? (opening-order collects staged)
                    (append (for/list ([part (in-list parts)]) (build-path staged part))
                            (list driver)))))

  (define real-shim (build-path (native-library-directory) shim))

  (define (link-shim! directory name)
    (make-directory* directory)
    (make-file-or-directory-link real-shim (build-path directory name)))

  (test-case "the shim opens after its preloads, and a preload that will not open is named"
    (with-native-layout (_staged collects)
      (define directory (build-path collects "torch-native-cuda"))
      (define (open)
        (open-native-library (build-path directory "libtorchrkt") #:probe (lambda () usable)))
      (link-shim! directory shim)
      (write-manifest! collects `(("torch-native-cuda" ,shim)))
      (check-true (ffi-lib? (open)))
      (touch! (build-path collects "torch-native-cudnn") "libcudnn.so.9")
      (write-manifest! collects '(("torch-native-cudnn" "libcudnn.so.9")))
      (check-exn #rx"found but would not load.*libcudnn[.]so[.]9: " open)))

  (test-case "a driver found by directory is opened from there before the shim"
    (with-native-layout (staged collects)
      (define directory (build-path collects "torch-native-cuda"))
      (link-shim! directory shim)
      (write-manifest! collects '())
      (touch! staged "libcuda.so.1")
      (define (open driver-directory)
        (open-native-library (build-path directory "libtorchrkt")
                             #:probe (lambda () `(driver 13020 ((8 6)) ,driver-directory))))
      (check-true (ffi-lib? (open #f)))
      (check-exn (regexp (string-append "found but would not load.*"
                                        (regexp-quote (path->string staged)) ": "))
                 (lambda () (open (path->string staged))))))

  (test-case "messages about the CUDA shim advise its own package"
    (with-native-layout (_staged collects)
      (install-cpu! collects)
      (install-cuda! collects)
      (define cuda (collection-directory collects "torch-native-cuda"))
      (define cpu (collection-directory collects "torch-native"))
      (check-equal? (shim-package cuda linux) "torch-cuda-x86_64-linux")
      (check-equal? (shim-package cpu linux) "torch-x86_64-linux")
      (when (equal? (platform-package) "torch-x86_64-linux")
        (check-regexp-match #rx"raco pkg update torch torch-cuda-x86_64-linux\n"
                            (abi-stamp-problem bindings-abi-stamp #f cuda))
        (check-regexp-match #rx"raco pkg update torch torch-x86_64-linux\n"
                            (abi-stamp-problem bindings-abi-stamp #f cpu))
        (check-regexp-match #rx"came with torch-cuda-x86_64-linux"
                            (native-library-load-failure-message cuda "no"))
        (check-regexp-match #rx"hand-copied"
                            (native-library-load-failure-message cpu "no")))))

  (test-case "the fallback is one error-level line on rktorch-native"
    (define isolated (make-logger))
    (define receiver (make-log-receiver isolated 'debug))
    (parameterize ([current-logger isolated])
      (log-cpu-fallback "no NVIDIA driver was found"))
    (match (sync/timeout 0 receiver)
      [(vector level message _ topic)
       (check-equal? level 'error)
       (check-equal? topic 'rktorch-native)
       (check-equal? message
                     (string-append "rktorch-native: torch-cuda-x86_64-linux is installed, but"
                                    " torch uses the CPU library: no NVIDIA driver was found"))])
    (check-false (sync/timeout 0 receiver)))

  (define (probe-running program #:within [seconds 60])
    (with-temporary-directory (dir)
      (define file (build-path dir "driver.rkt"))
      (write-to-file program file)
      (probe-driver #:program file #:within seconds)))

  (test-case "a program that hangs is killed at the timeout"
    (define start (current-inexact-monotonic-milliseconds))
    (check-equal? (probe-running '(module driver racket/base (sync never-evt)) #:within 1)
                  '(timeout 1))
    (check-true (< (- (current-inexact-monotonic-milliseconds) start) 15000)))

  (define crashing-programs
    '((module driver racket/base
        (require ffi/unsafe)
        (write '(driver 13020 ((8 6)) #f))
        (flush-output)
        ((get-ffi-obj "abort" #f (_fun -> _void))))
      (module driver racket/base (error "no cuInit"))
      (module driver racket/base)))

  (test-case "a program that aborts, raises or says nothing has crashed"
    (for ([program (in-list crashing-programs)])
      (check-equal? (probe-running program) 'crashed)))

  (define answering `(module driver racket/base (collect-garbage) (write ',usable)))

  (test-case "a program's answer comes back"
    (check-equal? (probe-running answering) usable))

  (test-case "logging to stdout, as PLTSTDOUT asks, does not reach the answer"
    (parameterize ([current-environment-variables
                    (environment-variables-copy (current-environment-variables))])
      (putenv "PLTSTDOUT" "debug@GC")
      (check-equal? (probe-running answering) usable)))

  (test-case "an answer in no known form is unreadable, not a crash"
    (for ([text (in-list '("GC:" "(driver 13020)" "(driver new ((8 6)) #f)" "(driver 13020 (8 6) #f)"
                                 "(error)" "(none" ")"))])
      (check-equal? (probe-running `(module driver racket/base (write-string ,text))) 'unreadable
                    text)))

  (test-case "the real probe answers in a known form, and a process asks once"
    (define state (cuda-driver-state))
    (check-true (driver-state? state) (format "~s" state))
    (check-false (member state '(crashed unreadable)) (format "~s" state))
    (check-equal? (once-per-process #"rktorch-cuda-driver" unprobed) state))

  (test-case "an effect run once per process is claimed before it runs"
    (define runs 0)
    (define (run!)
      (run-once-per-process #"rktorch-test-effect"
                            (lambda ()
                              (set! runs (add1 runs))
                              (when (< runs 3)
                                (run!)))))
    (run!)
    (run!)
    (check-equal? runs 1))

  (define-runtime-path process-wide "../foreign/raw/process-wide.rkt")

  (test-case "a value made once is every place's"
    (check-equal? (once-per-process #"rktorch-test" (lambda () '(made "here" #f)))
                  '(made "here" #f))
    (check-equal? (once-per-process #"rktorch-test" unprobed) '(made "here" #f))
    (with-temporary-directory (dir)
      (define file (build-path dir "other-place.rkt"))
      (write-to-file
       `(module other-place racket/base
          (require racket/place (file ,(path->string process-wide)))
          (provide main)
          (define (main ch)
            (place-channel-put ch (once-per-process #"rktorch-test" (lambda () 'made-again)))))
       file)
      (define p (dynamic-place file 'main))
      (check-equal? (sync/timeout 60 p) '(made "here" #f))))

  (define ((fake-driver version capabilities #:init [init 0] #:device-error [device-error 0])
           _driver name _type)
    (match name
      ["cuInit" (lambda (_flags) init)]
      ["cuDriverGetVersion" (lambda () (values 0 version))]
      ["cuDeviceGetCount" (lambda () (values 0 (length capabilities)))]
      ["cuDeviceGet" (lambda (ordinal) (values device-error (+ 40 ordinal)))]
      ["cuDeviceGetAttribute"
       (lambda (attribute device)
         (match-define (list major minor) (list-ref capabilities (- device 40)))
         (values 0 (if (= attribute 75) major minor)))]))

  (define (asked lookup #:directory [directory #f])
    (driver-state 'driver directory #:lookup lookup))

  (test-case "the driver's state is its version, each GPU's capability and where it was"
    (check-equal? (asked (fake-driver 13020 '((8 6) (6 1)))) '(driver 13020 ((8 6) (6 1)) #f))
    (check-equal? (asked (fake-driver 13000 '((7 5))) #:directory "/usr/lib/wsl/lib")
                  '(driver 13000 ((7 5)) "/usr/lib/wsl/lib"))
    (check-equal? (asked (fake-driver 13020 '() #:init 803)) '(error 803))
    (check-equal? (asked (fake-driver 13020 '((8 6)) #:device-error 101)) '(error 101))
    (check-equal? (driver-state #f #f) 'none))

  (test-case "a driver the loader does not find by name is found by directory"
    (with-temporary-directory (dir)
      (define absent "libno-such-driver.so.1")
      (define empty-directory (path->string (build-path dir "empty")))
      (define holding (path->string (build-path dir "holding")))
      (link-shim! holding "libcuda.so.1")
      (define-values (none nowhere)
        (find-driver #:name absent #:directories (list empty-directory)))
      (check-false none)
      (check-false nowhere)
      (define-values (driver found-in)
        (find-driver #:name absent #:directories (list empty-directory holding empty-directory)))
      (check-not-false driver)
      (check-equal? found-in holding)
      (define-values (by-name directory)
        (find-driver #:name real-shim #:directories (list holding)))
      (check-not-false by-name)
      (check-false directory))))
