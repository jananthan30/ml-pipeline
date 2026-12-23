# Security Policy

## Scope

The plugin includes instructions, Claude Code hooks, Python runtime guards and an optional
Codex CLI controller. The installer copies files and appends the manual default to new host
instructions. The controller starts only on explicit invocation. No provider keys are stored by
the controller. Codex uses your existing CLI configuration and authentication.

Use a dedicated workspace and only data approved for your configured provider. Codex may send
prompts, file contents, tool output and plots to the provider. Treat the study directory, including
reports, transcripts, models and figures, as sensitive. Keep credentials and unrelated files out.
The writer uses the workspace-write sandbox and the reviewer uses read-only. They share access to
project files. Configured external tools may have their own permissions.

The checks defend against workflow mistakes. They cannot isolate holdout data from code with access
to raw records or prove that an arbitrary callback loaded the selected model. For high-assurance
evaluation use a separately controlled holdout service. Never load serialized models from untrusted
sources. A deployment requires a separate decision and is outside the managed workflow.

With `--challenger`, independent proposal and judging calls use temporary working directories
and the read-only sandbox. The controller withholds the reviewer's proposal from the challenger.
It sends the task contract, baseline scores, trial summaries and current candidate description.
Keep identifying or sensitive data out of these records. The temporary working directory keeps the contexts separate.
The same access limits still apply. The judge receives both proposals in random order.

## One-command CSV studies

Running the CSV launcher explicitly delegates the four gate decisions to Codex.
Use trusted, local inputs with a clear prediction boundary. The native worker runs
fixed Python operations, including model fitting. It sends field names, the objective,
diagnostics and summaries to Codex in a read-only temporary workspace. It does not
include the CSV file in the prompt. A read-only sandbox and tool-event checks do
not guarantee isolation from all host capabilities. Codex uses existing login
credentials and ignores the user configuration for these compact reviews. Verify
provider authorization first, particularly for organizations with custom routing.

Keep the output directory private. It can contain class names, example categories,
statistics, model artifacts and plots. The automatic feature screen cannot establish
what was knowable at a past prediction time. Supply the correct time and group keys,
remove post-outcome columns and inspect the final contract. A failed audit stops the
run. Preserve the audit trail and choose a fresh test cohort if a test was consumed.

## Reporting a Vulnerability

If you find a security issue (for example, a way this plugin's instructions could be abused
for prompt injection), please open a GitHub issue at
https://github.com/jananthan30/ml-pipeline/issues or use GitHub's private vulnerability
reporting on the repository. Reports are typically triaged within a week.

## Supported Versions

Only the latest release on `main` is supported.
