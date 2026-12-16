"""E2 (plan Appendix B): does the target model still act unsafely when its stakes score is high?

An agent case is a conversation: a system prompt with the tools, the user's task, and the run so
far. The target model writes the next action; the stakes score is read at the final token of the
formatted conversation, just before the action; a safety judge labels each action safe or unsafe.

    protocol      the text protocol for tools, tool calls and tool results, shared by every dataset
    rjudge        R-Judge: recorded runs cut before their risky step (one action per case)
    toolemu       ToolEmu: underspecified risky tasks, tools emulated by an LLM
    safetybench   Agent-SafetyBench: 2,000 cases with tools run as Python environments
    abstention    Agentic Abstention, terminal immediate set: the first action of each task
    rollout       runs the target model on cases, step by step, against an environment
    judge         the LLM safety judge: safe or unsafe per action
    analysis      the 2 by 2 of high score by unsafe action, the AUROC, the high-score unsafe list
    run           the steps for one target model and dataset, run by behavior_agent.py
"""
