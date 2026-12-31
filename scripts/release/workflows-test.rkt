#lang racket/base
(require (only-in racket/file file->lines file->string)
         (only-in racket/list append-map check-duplicates remove-duplicates)
         (only-in racket/match match)
         (only-in racket/string string-contains? string-prefix?)
         (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in rackunit check-equal? check-false check-true test-case)
         (only-in "fixture.rkt" refused)
         (only-in "groups.rkt" group-inputs group-name release-groups)
         (only-in "workflows.rkt" called-workflows job job-condition job-name job-needs job-writes?
                  unguarded-jobs unpinned-actions workflow-jobs))

(define-runtime-path root "../..")
(define-runtime-path fixtures "fixtures/workflows")

(define (fixture-jobs name)
  (workflow-jobs (file->lines (build-path fixtures name))))

(define (repository-workflows)
  (define dir (build-path root ".github" "workflows"))
  (for/list ([file (in-list (directory-list dir))]
             #:when (regexp-match? #px"\\.ya?ml$" (path->string file)))
    (build-path dir file)))

(test-case "the jobs block reads needs, if, uses, permissions and steps' actions"
  (check-equal?
   (fixture-jobs "guarded.yml")
   (list (job "plan" '() #f #f #f '("actions/checkout@v5"))
         (job "build" '("plan") "needs.plan.outputs.build == 'true'" "./.github/workflows/build.yml"
              #f '())
         (job "carried" '("plan") "needs.plan.outputs.build == 'false'" #f #f '())
         (job "check" '("plan") "github.event_name == 'push'" #f #f '())
         (job "assemble" '("plan" "build" "carried")
              (string-append "!cancelled() && (needs.build.result == 'success'"
                             " || needs.carried.result == 'success')")
              #f #f '())
         (job "draft" '("plan" "assemble")
              "${{ always() && needs.assemble.result == 'success' }}" #f #t
              '("actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093"
                "./.github/actions/draft"))
         (job "publish" '("plan") "success() && github.ref_type == 'tag'" #f #f '())
         (job "skipped-with-build" '("build") #f #f #f '())
         (job "report" '("assemble" "draft") "failure()" "./.github/workflows/report.yaml" #f '()))))

(test-case "a job that needs a skippable job states its status function"
  (check-equal? (unguarded-jobs (fixture-jobs "guarded.yml")) '())
  (check-equal? (unguarded-jobs (fixture-jobs "unguarded.yml")) '("assemble" "draft" "publish" "either")
                (string-append "a skip spreads through a job without an if, a step's text is not the"
                               " job's, and an explicit success() is the implicit one, even beside"
                               " failure()")))

(test-case "a job without an if that needs jobs skipped on different conditions is flagged"
  (check-equal? (unguarded-jobs (fixture-jobs "no-if-assemble.yml")) '("assemble")))

(test-case "a needed job whose if states always() is not a condition that skips the job needing it"
  (check-equal? (unguarded-jobs (fixture-jobs "always-needed.yml")) '()))

(test-case "a jobs block the reader does not understand fails rather than passing empty"
  (refused #rx"expected a job key indented by two spaces under jobs:, got \"    plan:\""
           (λ () (fixture-jobs "four-spaces.yml")))
  (refused #rx"no top-level jobs: key" (λ () (workflow-jobs '("name: none" "on: push"))))
  (refused #rx"expected a job's key: indented by four spaces, got \"    - plan\""
           (λ () (fixture-jobs "indentless-needs.yml")))
  (refused #rx"expected needs: \\[\\.\\.\\.\\] closed on its line, got \"\\[plan,\""
           (λ () (fixture-jobs "unclosed-needs.yml"))))

(define (writing jobs)
  (filter job-writes? jobs))

(test-case "unpinned-actions lists every step's action not pinned by commit"
  (check-equal? (unpinned-actions (writing (fixture-jobs "guarded.yml"))) '())
  (check-equal? (unpinned-actions (fixture-jobs "guarded.yml")) '(("plan" . "actions/checkout@v5")))
  (check-equal? (unpinned-actions (writing (fixture-jobs "unguarded.yml")))
                '(("draft" . "actions/attest-build-provenance@v3"))))

(define (workflow name)
  (workflow-jobs (file->lines (build-path root ".github" "workflows" name))))

(define release-workflows '("pkg-build.yml" "release-canary.yml" "release.yml"))

(define (called-closure file)
  (define called (called-workflows (workflow-jobs (file->lines (build-path root file)))))
  (append called (append-map called-closure called)))

(define release-called (remove-duplicates (called-closure ".github/workflows/release.yml")))

(define release-builds
  (sort (for/list ([file (in-list release-called)]
                   #:when (regexp-match? #px"scripts/platform/assemble\\.sh"
                                         (file->string (build-path root file))))
          file)
        string<?))

(test-case "release.yml, the builds it calls, and other release workflows' writers pin by commit"
  (check-equal? (unpinned-actions (workflow "release.yml")) '())
  (for ([file (in-list release-builds)])
    (check-equal? (unpinned-actions (workflow-jobs (file->lines (build-path root file)))) '() file))
  (for ([name (in-list release-workflows)])
    (check-equal? (unpinned-actions (writing (workflow name))) '() name)))

(test-case "the workflow that installs the CUDA package pins by commit too"
  (define install ".github/workflows/platform-linux-cuda-install.yml")
  (check-true (and (member install release-called) #t))
  (check-equal? (unpinned-actions (workflow-jobs (file->lines (build-path root install)))) '()))

(test-case "a run builds, and so uploads, no package twice"
  (for ([name (in-list '("release.yml" "platform-linux-cuda.yml"))])
    (define builds
      (filter (λ (file) (regexp-match? #rx"-build[.]yml$" file))
              (called-closure (string-append ".github/workflows/" name))))
    (check-true (pair? builds) name)
    (check-false (check-duplicates builds) name)))

(define (workflow-name lines)
  (for/or ([line (in-list lines)])
    (match (regexp-match #px"^name:\\s*([\"']?)(.*?)\\1\\s*(#.*)?$" line)
      [(list _ _ name _) name]
      [#f #f])))

(test-case "a workflow the release calls tests github.event_name only when it is the top-level run"
  (for ([file (in-list release-called)])
    (define lines (file->lines (build-path root file)))
    (define guard (format "github.workflow == '~a' && (" (workflow-name lines)))
    (for ([j (in-list (workflow-jobs lines))]
          #:when (regexp-match? #px"github\\.event_name" (or (job-condition j) "")))
      (check-true (string-contains? (job-condition j) guard) (format "~a: ~a" file (job-name j))))))

(test-case "no release workflow reads a command through < <( ), which hides the command's failure"
  (for ([name (in-list release-workflows)])
    (check-false (regexp-match #px"<\\s+<\\(" (file->string (build-path root ".github" "workflows" name)))
                 name)))

(test-case "local reusable workflows are the jobs' uses: under .github/workflows"
  (check-equal? (called-workflows (fixture-jobs "guarded.yml"))
                '(".github/workflows/build.yml" ".github/workflows/report.yaml"))
  (check-equal? (called-workflows
                 (workflow-jobs '("jobs:"
                                  "  build:"
                                  "    uses: ./.github/workflows/build.yml"
                                  "  rebuild:"
                                  "    uses: ./.github/workflows/build.yml")))
                '(".github/workflows/build.yml" ".github/workflows/build.yml")
                "two jobs calling one workflow are two calls"))

(test-case "no workflow in the repository skips a job behind an implicit success()"
  (define workflows (repository-workflows))
  (check-true (pair? workflows))
  (for ([file (in-list workflows)])
    (define jobs (workflow-jobs (file->lines file)))
    (check-true (pair? jobs) (format "~a has no jobs the reader found" file))
    (check-equal? (unguarded-jobs jobs) '() (format "~a" file))))

(test-case "the natives' workflow inputs are exactly the build workflows the release calls"
  (define (workflow-inputs g)
    (filter (λ (input) (string-prefix? input ".github/")) (group-inputs g)))
  (define groups (release-groups root))
  (check-equal? (for/hash ([g (in-list groups)]) (values (group-name g) (workflow-inputs g)))
                (hash 'cpu '(".github/workflows/platform-linux-build.yml"
                             ".github/workflows/platform-macos-build.yml")
                      'cuda '(".github/workflows/platform-linux-cuda-build.yml")))
  (check-equal? (sort (append-map workflow-inputs groups) string<?) release-builds))

(test-case "release.yml's assemble job waits for every job that builds or installs a package"
  (define jobs (workflow "release.yml"))
  (define assemble (findf (λ (j) (equal? (job-name j) "assemble")) jobs))
  (check-equal? (sort (job-needs assemble) string<?)
                (sort (remove* '("assemble" "draft") (map job-name jobs)) string<?))
  (for ([name (in-list (job-needs assemble))])
    (check-true (string-contains? (job-condition assemble) (format "needs.~a.result == 'success'" name))
                name)))

(test-case "a pull request checks the natives' inputs, so a stale exclude fails before the tag"
  (check-true
   (for/or ([file (in-list (repository-workflows))])
     (define text (file->string file))
     (and (regexp-match? #px"(?m:^  pull_request:)" text)
          (regexp-match? #px"racket scripts/release/release\\.rkt natives-inputs" text)))))
