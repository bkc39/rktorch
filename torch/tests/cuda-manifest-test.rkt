#lang racket/base

(module+ test
  (require (only-in racket/file display-lines-to-file write-to-file)
           (only-in racket/list first last)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in racket/string string-contains? string-prefix? string-replace)
           rackunit
           (only-in setup/dirs find-share-dir)
           (only-in (submod "../foreign/raw/cuda-package.rkt" checked)
                    current-cuda-root incomplete-package-reason manifest-wheels preload-files)
           (only-in "../foreign/raw/cuda-package.rkt"
                    cuda-wheel-members cuda-wheel-name cuda-wheel-url cuda-wheel-version
                    wheel-member-path)
           (only-in "../private/util.rkt" with-temporary-directory)
           (only-in "private/cuda-wheels.rkt"
                    place-wheel! unarchived-wheel wheel->datum write-manifest!)
           (only-in "private/native-layout.rkt" touch! with-native-layout))

  (define-runtime-path shipped-manifest "../../pkgs/torch-cuda-x86_64-linux/preload.rktd")

  (define (position file files)
    (length (member file (reverse files))))

  (when (file-exists? shipped-manifest)
    (test-case "the shipped preload.rktd pins NVIDIA's wheels on PyPI, dependencies first"
      (define wheels (manifest-wheels (simplify-path shipped-manifest)))
      (define files
        (for*/list ([wheel (in-list wheels)]
                    [member (in-list (cuda-wheel-members wheel))])
          (match-define (regexp #rx"[^/]+$" (list file)) (wheel-member-path member))
          file))
      (check-equal? (length files) 25)
      (check-equal? (first files) "libcudart.so.13")
      (check-equal? (last files) "libcudnn.so.9")
      (check < (position "libcublasLt.so.13" files) (position "libcublas.so.13" files))
      (check < (position "libnvJitLink.so.13" files) (position "libcusparse.so.12" files))
      (check < (position "libcusparse.so.12" files) (position "libcusolver.so.12" files))
      (for ([wheel (in-list wheels)])
        (define url (cuda-wheel-url wheel))
        (check-true (string-prefix? url "https://files.pythonhosted.org/packages/") url)
        (check-true (string-contains? url (format "/~a-~a-py3-"
                                                  (string-replace (cuda-wheel-name wheel) "-" "_")
                                                  (cuda-wheel-version wheel)))
                    url)))

    (test-case "every library the shipped preload.rktd lists is needed"
      (with-native-layout (_staged collects)
        (define shim-home (touch! (build-path collects "torch-native-cuda") "shim"))
        (define wheels (manifest-wheels (simplify-path shipped-manifest)))
        (write-manifest! shim-home wheels)
        (for ([wheel (in-list wheels)])
          (check-regexp-match (regexp-quote (format "~a ~a is not downloaded"
                                                    (cuda-wheel-name wheel)
                                                    (cuda-wheel-version wheel)))
                              (incomplete-package-reason shim-home "shim"))
          (place-wheel! wheel))
        (check-false (incomplete-package-reason shim-home "shim")))))

  (define dnn (unarchived-wheel "nvidia-cudnn-cu13" "9.24.0.43" "libcudnn.so.9"))

  (define (altered key value)
    (list (for/list ([field (in-list (wheel->datum dnn))])
            (if (and (pair? field) (eq? (car field) key))
                (cons key value)
                field))))

  (define malformed-manifests
    `(,(wheel->datum dnn)
      not-a-list
      (("torch-native-cudnn" "libcudnn.so.9"))
      ,(altered 'version '("../9"))
      ,(altered 'version '(9))
      ,(altered 'sha256 '("0123"))
      ,(altered 'size '("1"))
      ,(altered 'members '("nvidia/libcudnn.so.9"))
      ,(altered 'members '(("nvidia/.." 1)))
      ,(altered 'members '(("nvidia/libcudnn.so.9" 0)))
      (("../nvidia" ,@(cdr (wheel->datum dnn))))))

  (define (check-malformed manifest)
    (check-exn #rx"preload[.]rktd is malformed: .*Reinstall torch-cuda-x86_64-linux"
               (lambda () (preload-files manifest))))

  (test-case "a malformed preload.rktd raises, naming the file"
    (with-temporary-directory (dir)
      (define manifest (write-manifest! dir '()))
      (check-equal? (preload-files manifest) '())
      (for ([datum (in-list malformed-manifests)])
        (write-to-file datum manifest #:exists 'truncate)
        (check-malformed manifest))
      (for ([text (in-list '("" "((\"a\" \"b\")" "() ()"))])
        (display-lines-to-file (list text) manifest #:exists 'truncate)
        (check-malformed manifest))))

  (test-case "a user's libraries are under the addon directory, an installation's under its share"
    (check-equal? ((current-cuda-root) 'user) (find-system-path 'addon-dir))
    (check-equal? ((current-cuda-root) 'installation) (find-share-dir))))
