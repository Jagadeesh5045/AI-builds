# AgentGo in miniature: path-directed testing for LLM agents

**Trending source (29 December 2026):** "Where Should This Agent Go?
Path-Directed Testing for LLM Agent Execution" by Jincheng Wang and Min
Zheng (arXiv:2612.44623v1), presenting **AgentGo**, described as the first
path-directed testing framework for directive-following LLM agents.
Enterprises govern agents with natural-language directives (skills, system
prompts, standard operating procedures), but checking one specific
conditional path is hard: the directive is unstructured, and a trace has to
be audited both for path adherence and for rule compliance. AgentGo compiles
the directive into an agent control-flow graph (ACFG), models a target path
as an ordered sequence of branch decisions, solves the joint guards with Z3
to synthesise a concrete user prompt, then aligns the execution trace over
the full graph and uses a three-judge oracle to separate passes from path
deviations, execution violations, generation issues and environment limits.
The paper reports, over 269 directives and 4,808 runs across two harnesses
and four LLMs, macro target yield rising from 58.0% to 88.2% (+30.2%),
2.07x more agent faults uncovered, 727 fault runs exposed, and 56.5% of
execution violations occurring along aligned paths. Those are the paper's
figures, not results from this code.
Source: https://syncai.news/article/where-should-this-agent-go-path-directed-testing-for-llm-agent-execution-1b1a6d

## What this miniature does

Standard library only, one refund-handling directive compiled by hand into
an ACFG with typed input variables (intent, amount, receipt, risk, consent,
region) and six root-to-leaf paths: general help, automatic refund, request
receipt, manual review, manager approval and request consent.

1. **Path enumeration.** Every root-to-leaf path is listed with the branch
   decisions that define it. The six paths partition the 288-assignment
   input space exactly, which the tests verify.
2. **Joint-guard solving.** For each target path, the solver searches the
   finite input domains for one assignment satisfying every branch decision
   at once (the step AgentGo does with Z3) and renders it as a concrete
   user prompt. A contradictory target path returns unsatisfiable instead
   of producing a prompt that can never reach it.
3. **Trace oracle.** An observed trace is aligned against the target path
   and classified as pass, path deviation (with the divergence step),
   execution violation (right path, but required actions missing or
   forbidden actions taken), generation issue, or environment limit.
   Environment and generation failures take precedence, because an
   untrustworthy trace is not evidence about the path.

## Results from running it

| Target leaf | Inputs reaching it | Random-prompt yield |
| --- | ---: | ---: |
| general_help | 192 | 0.667 |
| auto_refund | 24 | 0.083 |
| request_receipt | 24 | 0.083 |
| manual_review | 24 | 0.083 |
| manager_approval | 12 | 0.042 |
| request_consent | 12 | 0.042 |

- Macro target yield of uniform random prompts, computed exactly from the
  domains: **0.167**. Two thirds of random inputs land on the general-help
  path, while the consent-gated paths are reached only 1 time in 24, so
  random testing starves exactly the branches with the strictest rules.
- Macro target yield of path-directed prompts: **1.000**, one synthesised
  prompt per path, by construction.
- The trace oracle classifies **30/30** fault-injected traces correctly
  (one trace of each outcome class per path). Half of the aligned traces
  in that suite are execution violations: the agent walked the right nodes
  and still broke the action rules, which is the failure class the paper
  highlights and the one a path-only check would pass.

## Honest limits

- The directive is compiled into the graph by hand. AgentGo's hard part,
  extracting an ACFG from unstructured natural language, is not attempted
  here.
- Exhaustive search over small finite domains replaces Z3. It is exact for
  this toy but does not scale to string, numeric-range or cross-field
  guards the way an SMT solver does.
- The oracle is deterministic rule checking over a structured trace, not
  AgentGo's alignment-assisted three-judge setup, and the fault suite is
  injected rather than observed from a live model, so 30/30 measures the
  classifier against its own definitions, not real-world detection.
- Yield figures assume uniform random inputs. Real user traffic is skewed,
  which usually makes rare-path starvation worse, not better.

## Run it

```bash
python3 agentgo.py        # experiment table
python3 -m unittest -v    # 16 tests
```
