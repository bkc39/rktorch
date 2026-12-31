#lang racket/base
(require (only-in rackunit check-equal? test-case)
         (only-in "../../torch/private/util.rkt" with-temporary-directory)
         (only-in "fixture.rkt" make-root refused stamp-a stamp-b)
         (only-in "plan.rkt" plan-outputs release-plan))

(define (natives version #:stamp [stamp stamp-a] #:inputs [inputs "inputs-a"])
  (hasheq 'native-version version 'abi-stamp stamp 'natives-inputs inputs))

(define (checked #:cpu [cpu (natives "0.1")]
                 #:cuda [cuda (natives "0.5")]
                 #:tag [tag "v0.0.3"]
                 #:version [version "0.0.3"])
  (hasheq 'tag tag 'version version 'natives (hasheq 'cpu cpu 'cuda cuda)))

(define released
  (hasheq 'tag "v0.0.2"
          'version "0.0.2"
          'natives (hasheq 'cpu (hash-set (natives "0.1") 'natives-tag "v0.0.1")
                           'cuda (hash-set (natives "0.5") 'natives-tag "v0.0.2"))))

(define (plan checked previous #:torch-minimum [minimum "0.0.3"])
  (with-temporary-directory (dir)
    (make-root dir #:version "0.0.3" #:torch-minimum minimum)
    (release-plan dir checked previous)))

(define carried (hasheq 'cpu "v0.0.1" 'cuda "v0.0.2"))

(test-case "each group is built or carried on its own, and a carried one keeps the tag that built it"
  (check-equal? (plan (checked) #f) (hasheq 'cpu #f 'cuda #f))
  (check-equal? (plan (checked) released) carried)
  (check-equal? (plan (checked #:cuda (natives "0.6")) released) (hash-set carried 'cuda #f))
  (check-equal? (plan (checked #:cpu (natives "0.2")) released) (hash-set carried 'cpu #f))
  (check-equal? (plan (checked #:cpu (natives "0.2" #:stamp stamp-b #:inputs "inputs-b")
                               #:cuda (natives "0.6" #:stamp stamp-b #:inputs "inputs-b"))
                      released)
                (hasheq 'cpu #f 'cuda #f)))

(test-case "a group the previous release did not have is built"
  (check-equal? (plan (checked) (hash-update released 'natives (λ (groups) (hash-remove groups 'cuda))))
                (hash-set carried 'cuda #f)))

(define cpu-advice
  (string-append "bump native-version in torch/info.rkt, torch's #:platform deps and"
                 " pkgs/torch-aarch64-macosx/info.rkt and pkgs/torch-x86_64-linux/info.rkt$"))
(define cuda-advice "; bump version in pkgs/torch-cuda-x86_64-linux/info.rkt$")

(test-case "a changed ABI stamp or inputs under a released version fail, naming the file to bump"
  (define (check-refused message cpu cuda)
    (refused (regexp message) (λ () (plan (checked #:cpu cpu #:cuda cuda) released))))
  (check-refused (string-append "the ABI stamp is b+, but the cpu natives released at v0.0.1 have a+"
                                ".*" cpu-advice)
                 (natives "0.1" #:stamp stamp-b) (natives "0.6" #:stamp stamp-b))
  (check-refused (string-append "the ABI stamp is b+, but the cuda natives released at v0.0.2 have a+"
                                ".*" cuda-advice)
                 (natives "0.2" #:stamp stamp-b) (natives "0.5" #:stamp stamp-b))
  (check-refused (string-append "the cpu natives' inputs .* changed since v0.0.1, but their version"
                                " is still 0.1; " cpu-advice)
                 (natives "0.1" #:inputs "inputs-b") (natives "0.5"))
  (check-refused (string-append "the cuda natives' inputs .* changed since v0.0.2, but their version"
                                " is still 0.5" cuda-advice)
                 (natives "0.1") (natives "0.5" #:inputs "inputs-b")))

(test-case "a group's version may not go backwards"
  (refused #rx"the cpu natives' version 0.0.9 is older than 0.1, released at v0.0.1"
           (λ () (plan (checked #:cpu (natives "0.0.9")) released)))
  (refused #rx"the cuda natives' version 0.4 is older than 0.5, released at v0.0.2"
           (λ () (plan (checked #:cuda (natives "0.4")) released))))

(test-case "the version may not go backwards, and repeats only under a new tag"
  (refused #rx"version 0.0.1 is older than 0.0.2, released at v0.0.2"
           (λ () (plan (checked #:version "0.0.1" #:tag "v0.0.1") released)))
  (check-equal? (plan (checked #:version "0.0.2" #:tag "v0.0.2-post") released) carried)
  (refused #rx"v0.0.2 is the previous release's tag already"
           (λ () (plan (checked #:version "0.0.2" #:tag "v0.0.2") released))))

(test-case "a package this release builds asks for this torch; a carried one keeps its older minimum"
  (check-equal? (plan (checked) released #:torch-minimum "0.0.2") carried)
  (refused (regexp (string-append "builds torch-cuda-x86_64-linux, whose info.rkt depends on torch at"
                                  " #:version \"0.0.2\"; it must ask for .* \"0.0.3\""))
           (λ () (plan (checked #:cuda (natives "0.6")) released #:torch-minimum "0.0.2"))))

(test-case "a previous manifest without its fields fails"
  (for ([key (in-list '(tag version natives))])
    (refused #rx"the previous manifest.json needs the strings tag and version, and a natives table"
             (λ () (plan (checked) (hash-set released key 1)))))
  (for ([key (in-list '(native-version abi-stamp natives-inputs natives-tag))])
    (define groups (hash-ref released 'natives))
    (define cuda (hash-remove (hash-ref groups 'cuda) key))
    (refused #rx"the previous manifest.json's cuda natives need the strings"
             (λ () (plan (checked) (hash-set released 'natives (hash-set groups 'cuda cuda)))))))

(test-case "the workflow reads each group's outputs by its name"
  (define cuda (natives "0.6" #:stamp stamp-b #:inputs "inputs-b"))
  (check-equal? (plan-outputs (checked #:cuda cuda) (hasheq 'cpu "v0.0.1" 'cuda #f))
                `((tag . "v0.0.3")
                  (version . "0.0.3")
                  (cpu-build . "false")
                  (cpu-natives-tag . "v0.0.1")
                  (cpu-native-version . "0.1")
                  (cpu-abi-stamp . ,stamp-a)
                  (cpu-natives-inputs . "inputs-a")
                  (cuda-build . "true")
                  (cuda-natives-tag . "v0.0.3")
                  (cuda-native-version . "0.6")
                  (cuda-abi-stamp . ,stamp-b)
                  (cuda-natives-inputs . "inputs-b"))))
