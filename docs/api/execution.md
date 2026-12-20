<!-- SPDX-License-Identifier: Apache-2.0 -->

# Execution API

Host and execution tokens, executors, scoped submission, and completion waiting.
`glump::host` selects synchronous host operations; `glump::execute` opens an
execution scope whose callback receives an execution handle, and returns a
dependency that can be passed to `glump::wait`. The trait class templates
document the customization points used by custom executors and executions. See
{doc}`../guides/tokens-and-execution` and {doc}`../guides/extending`.

```{doxygengroup} glump_execution
:content-only:
```
