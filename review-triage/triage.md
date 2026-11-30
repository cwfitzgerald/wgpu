# wgpu PR triage

Last update: 2026-11-30. All dates are UTC, as GitHub gives them.

This is a pre-review pass over the open PRs in gfx-rs/wgpu: 184 open PRs (131 ready for review, 53 drafts), and the 3 issues assigned to [@cwfitzgerald](https://github.com/cwfitzgerald). Merge queue PRs from Mergify are not counted. PRs that a member approved and sent to the merge queue are not in this file, merged or not. It is read only. No code was built or tested, and nothing was posted to GitHub. CI status comes from GitHub check runs. Findings that are reasoned from code, not run, are marked as such in the details.

**Order of this file.**

1. Attention first, then the PRs that must land in the v31 release.
2. Priority 1: ready PRs that are assigned to you.
3. Priority 2: ready PRs by other people that are not assigned to you.
4. Priority 3: your own PRs, drafts, Renovate PRs, issues.
5. Cross-cutting notes, then one entry for each PR.

In priorities 1 and 2, the PRs that wait on a maintainer come first, because a maintainer can move them. Each table is sorted by the wait, longest first.

**Waiting (days)** is the number of days since the event that started the current wait:

- the first push or reply of the author after the last review contact, or the day the PR was last marked ready, if that is later than the contact;
- the day the PR was marked ready or opened, if it has no review contact;
- the last review contact, if the author did nothing after it. This is the usual case in "Waiting on the author", and for a PR that waits on a maintainer for an approval, a decision or the queue command.

A review contact is a review, a comment or an inline comment by a member, owner or collaborator who is not the author. The **Waiting** line of each entry gives the start date and the reason. Drafts have no wait.

## Attention first

- **Three approved PRs need only the queue command.** [#10959](https://github.com/gfx-rs/wgpu/issues/10959) (yours; approved by andyleiserson on 2026-11-16), [#11168](https://github.com/gfx-rs/wgpu/issues/11168) (approved by Vecvec) and [#10992](https://github.com/gfx-rs/wgpu/issues/10992) (approved by ErichDonGubler).
- **CI never ran on [#11000](https://github.com/gfx-rs/wgpu/issues/11000).** All 8 workflows show `action_required` for a first-time contributor; approve the runs. It fixes device loss on Windows on AMD and NVIDIA GPUs. It also needs a policy decision and a review.
- **Five PRs wait only on a member approval.** [#11090](https://github.com/gfx-rs/wgpu/issues/11090) and [#10901](https://github.com/gfx-rs/wgpu/issues/10901) (approved by inner-daemons), [#11108](https://github.com/gfx-rs/wgpu/issues/11108) and [#11165](https://github.com/gfx-rs/wgpu/issues/11165) (sagudev) and [#11080](https://github.com/gfx-rs/wgpu/issues/11080) (JMS55) show `REVIEW_REQUIRED`, because GitHub does not count a collaborator approval. [#11090](https://github.com/gfx-rs/wgpu/issues/11090) is the most important: a third party reports that the bug breaks all Bevy 0.20 sprites on DX12.
- **Six fixes for naga panics, a naga hang and a query-set validation hole are in "Must land".** Untrusted input can reach all of them: [#11081](https://github.com/gfx-rs/wgpu/issues/11081), [#11124](https://github.com/gfx-rs/wgpu/issues/11124), [#10661](https://github.com/gfx-rs/wgpu/issues/10661), [#11044](https://github.com/gfx-rs/wgpu/issues/11044), [#11123](https://github.com/gfx-rs/wgpu/issues/11123) and [#11091](https://github.com/gfx-rs/wgpu/issues/11091).
- **Three PRs must not land as they are.** [#11120](https://github.com/gfx-rs/wgpu/issues/11120) makes acceleration structure builds reachable from untrusted content, and wgpu-core does no same-device check on them (high, from code). [#11042](https://github.com/gfx-rs/wgpu/issues/11042) lets a short WGSL shader with a large `@size` make naga allocate gigabytes (high, from code). [#11128](https://github.com/gfx-rs/wgpu/issues/11128) gives safe API a buffer that a different process can write.
- **[#10866](https://github.com/gfx-rs/wgpu/issues/10866) fell out of the merge queue.** teoxoy approved and queued it on 2026-11-23. Its own test does not compile on trunk (`texture_binding_view_dimension` is missing, `tests/tests/wgpu-gpu/framebuffer_reuse.rs:30`). The author must fix it.
- **The v31 milestone has two open items.** [#11077](https://github.com/gfx-rs/wgpu/issues/11077) (indirect trace rays) has an open "changes requested" review from Vecvec; the blocking item is fixed, and one design question is open. Issue [#10659](https://github.com/gfx-rs/wgpu/issues/10659) (`debugPrintf` format strings are not unescaped) has no PR and no assignee.
- **Two problems of high importance have only competing PRs.** Multiview: wgpu-core marks layers outside the mask as initialized, so safe API can read uninitialized memory; your draft [#11051](https://github.com/gfx-rs/wgpu/issues/11051) and the draft [#10804](https://github.com/gfx-rs/wgpu/issues/10804) both fix it, and both have conflicts. Vector flattening: the draft [#11037](https://github.com/gfx-rs/wgpu/issues/11037) by andyleiserson replaces [#9940](https://github.com/gfx-rs/wgpu/issues/9940), which has a high finding and must not land as it is.
- **The v30 branch cannot pass its MSRV Minimal Versions job.** `Cargo.toml` on v30 patches `libtest-mimic` to your fork at rev `9979b3c`, which no branch of the fork holds. Push a branch that holds `9979b3c`, or drop the patch on v30. This blocks [#10985](https://github.com/gfx-rs/wgpu/issues/10985) and any v30.0.3. A second user asked for a v30.0.3 on [#10985](https://github.com/gfx-rs/wgpu/issues/10985) and has no reply.
## Must land in the v31 release

This section lists the ready PRs with high importance or low effort; the **Release** line of each entry gives both, with the reason. It leaves out PRs with the verdict "Close", Renovate PRs, and drafts that do not compete with a ready PR.

### High importance or release milestone (15)

High importance: the PR fixes undefined behavior that safe API can reach, a panic or a hang on untrusted input, a validation hole, or a crash, device loss, wrong output or unbounded leak on common hardware. [#11077](https://github.com/gfx-rs/wgpu/issues/11077) is in the v31 milestone. The drafts [#11037](https://github.com/gfx-rs/wgpu/issues/11037), [#11051](https://github.com/gfx-rs/wgpu/issues/11051) and [#10804](https://github.com/gfx-rs/wgpu/issues/10804) are in the table because each replaces or competes with a PR for one of these problems.

| PR | Title | Waiting (days) | Effort | Reason | Step |
|---|---|---|---|---|---|
| [#9940](https://github.com/gfx-rs/wgpu/issues/9940) | fix(naga): Additional cases of vector flattening | 40 | high | It fixes wrong constant results and a const-eval panic on untrusted WGSL, but it adds an exponential SPIR-V constant writer. | Ping author (andyleiserson) on jimblandy's two 2026-10-21 threads. |
| [#10661](https://github.com/gfx-rs/wgpu/issues/10661) | naga: Fix process_overrides panic on anonymous overrides | 14 | low | About 50 lines that fix a naga panic on untrusted shaders; it needs a snapshot test and a rebase. | Ping author (SAY-5) about the requested snapshot test. If the author does not reply, take over (the change is about 50 lines). |
| [#11000](https://github.com/gfx-rs/wgpu/issues/11000) | Return a timeout instead of losing the device when the Vulkan acquire… | 11 | medium | It needs a policy decision, a CI run and a review of the swapchain state, and it fixes device loss that users hit on AMD and NVIDIA GPUs on Windows under heavy GPU load. | Decide on the agent-authorship policy for this PR, and approve the workflow runs. |
| [#11044](https://github.com/gfx-rs/wgpu/issues/11044) | fix(naga): limit inlined function size in validator | 9 | low | The diff is small and written by a maintainer, and it stops a short untrusted shader from making an exponentially large program for drivers that inline all calls ([#10900](https://github.com/gfx-rs/wgpu/issues/10900)). | Decide the limit value, then approve. |
| [#11069](https://github.com/gfx-rs/wgpu/issues/11069) | [dx12] Free intermediate copy buffers through the allocator | 9 | low | The fix is 15 lines with a regression test, and it stops an unbounded GPU memory leak on the default Windows back end for each buffer/texture copy at an unaligned offset. | Approve. |
| [#11081](https://github.com/gfx-rs/wgpu/issues/11081) | naga: enforce callee ordering on Statement::Call during handle valida… | 8 | low | A three-line validator fix stops a panic in the analyzer that a forward or recursive `void` call causes, and glsl-in on trunk makes such calls from valid and from recursive GLSL. | Approve and queue. It does not depend on [#11088](https://github.com/gfx-rs/wgpu/issues/11088). |
| [#11090](https://github.com/gfx-rs/wgpu/issues/11090) | Address the first instance offset being misused | 7 | low | The change is about 90 lines in one file with good snapshots, and it fixes wrong rendering that users hit on DX12 (all Bevy 0.20 sprites, on Intel and NVIDIA). | Approve and queue; it is a high-impact DX12 fix with a collaborator approval and a third-party confirmation. |
| [#11077](https://github.com/gfx-rs/wgpu/issues/11077) | Indirect trace rays | 6 | medium | It is in the v31 milestone. | Ask Vecvec to re-review (the blocking item is fixed) and to say whether the compute-pass validation is acceptable. |
| [#11123](https://github.com/gfx-rs/wgpu/issues/11123) | fix(core): Validate all cmdbufs before deferred query set resolution | 4 | low | Untrusted content can make wgpu-core copy never-written query slots, which on Vulkan can hang the GPU or lose the device, and the fix is a small code move. | Approve. |
| [#11124](https://github.com/gfx-rs/wgpu/issues/11124) | [naga] Reject out-of-range `f16` conversions in const-expressions | 4 | low | It fixes a naga panic on untrusted WGSL (`i32(f16(65520i))` with `enable f16`, reachable from WebGPU), and the remaining fix is a one-line range check. | Ask the author for the spec range check and the template sections. Land it in either order with [#11047](https://github.com/gfx-rs/wgpu/issues/11047) (only `CHANGELOG.md` conflicts between them). |
| [#11091](https://github.com/gfx-rs/wgpu/issues/11091) | fix: return a SPIR-V writer error for unsupported pointer arguments | 1 | high | Untrusted WGSL such as `take(&s.a)` passes validation and panics the SPIR-V writer ([#4540](https://github.com/gfx-rs/wgpu/issues/4540)), but the agreed fix is a rework that moves the rule into the validator ([#6875](https://github.com/gfx-rs/wgpu/issues/6875)). | Wait for the rework; ask for the agent-disclosure boxes at the same time. |
| [#11169](https://github.com/gfx-rs/wgpu/issues/11169) | Complete outstanding work when the hal reports device loss during poll | 1 | medium | A wgpu-core lifecycle change that needs a careful review, and it removes a panic that every device loss seen by `poll` causes on all back ends. | Ask the author to rebase, then ask andyleiserson to review, since he asked for the split. |
| [#10804](https://github.com/gfx-rs/wgpu/issues/10804) (draft) | Multiview fixes | draft | high | It includes the wgpu-core fix for multiview layers that expose uninitialized memory (it overlaps with [#11051](https://github.com/gfx-rs/wgpu/issues/11051)), but it is a 57-file branch with GLES and Metal work and it conflicts with trunk. | Ask the author to rebase and split. Decide between this PR and [#11051](https://github.com/gfx-rs/wgpu/issues/11051) for the per-layer initialization fix. |
| [#11037](https://github.com/gfx-rs/wgpu/issues/11037) (draft) | fix(naga): Move vector flattening from IR to frontends | draft | high | It fixes invalid SPIR-V output (a Firefox bug) and wrong constant evaluation in naga, but the diff is large and conflicts with trunk. | Ask the author when the PR leaves draft. Decide between this PR and [#9940](https://github.com/gfx-rs/wgpu/issues/9940). |
| [#11051](https://github.com/gfx-rs/wgpu/issues/11051) (draft) (yours) | Apply multiview load and store operations only to masked layers | draft | high | Wgpu-core marks unmasked layers as initialized, so safe API can read uninitialized memory, and the DX12 part needs hardware tests. | Rebase, undraft, and tell the author of [#10804](https://github.com/gfx-rs/wgpu/issues/10804) which PR has the layer tracking. |

### Low effort, normal importance (18)

Each needs one review of a small diff, plus at most small fixes.

| PR | Title | Waiting (days) | Reason | Step |
|---|---|---|---|---|
| [#10694](https://github.com/gfx-rs/wgpu/issues/10694) | fix(wgsl-in): NotInScope error for `rayQueryGenerateIntersection` arg… | 40 | A small scope fix that needs one review and one CI rerun. | Merge (rerun the SPIR-V validate job, then approve and queue) |
| [#10796](https://github.com/gfx-rs/wgpu/issues/10796) | fix(hlsl-out): handle overflowing storage buffer offsets | 21 | The diff is small and approved, but the naga panic occurs only with overflow checks on, and in release builds the wrap stays inside the same bound buffer. | Ask the author to rebase and answer the inline comment; mention finding 1 as a follow-up. |
| [#10959](https://github.com/gfx-rs/wgpu/issues/10959) | Fix indirect draw validation panic on noop | 14 | An approved fix for a panic in indirect draw validation on adapters with an offset alignment below 4; it needs only the queue command. | Answer andyleiserson's question in one line and queue it. |
| [#10288](https://github.com/gfx-rs/wgpu/issues/10288) | [naga] fix validator panic on non-constant indexing of acceleration s… | 10 | The code fix is 6 lines plus one Vulkan capability line, and it removes a naga validator panic that a shader can cause when the embedder enables `ACCELERATION_STRUCTURE_BINDING_ARRAY`. | Review the 6-line analyzer change and the Vulkan capability line; decide on the agent-disclosure policy for the acoliver PRs. |
| [#10901](https://github.com/gfx-rs/wgpu/issues/10901) | Naga coop store emit | 10 | One small front-end fix with a test and one member approval are left, and the PR fixes a spv-out panic in an experimental feature (cooperative matrices). | Ask Sandvoxel to make abstract-integer strides `u32` (finding 1); after that, approve. |
| [#11040](https://github.com/gfx-rs/wgpu/issues/11040) | fix(naga hlsl-out): Don't generate duplicate image query functions | 9 | The diff is small and correct for the access-mode case, but a second duplicate case with the same cause stays, and the bug makes DX12 shader compilation fail for valid WGSL. | Review, and ask the author to extend the normalization to storage formats that share an HLSL type. |
| [#11047](https://github.com/gfx-rs/wgpu/issues/11047) | fix(naga): const-evaluate casts from f64, i64 and u64 | 9 | The diff is small and mechanical with good tests, and it fixes valid native shaders (`f64`/`i64`/`u64` const casts) that naga rejects. | Review and ask for a rebase. Land it in either order with [#11124](https://github.com/gfx-rs/wgpu/issues/11124) (only `CHANGELOG.md` conflicts between them). |
| [#11101](https://github.com/gfx-rs/wgpu/issues/11101) | fix(core): skip the redundant surface transition at present | 7 | A small diff with a correct invariant (checked in code), and it recovers a present-cost regression from v29 that shows only without vsync. | Review the 19-line diff against finding 1 and ask the author for the test. |
| [#11108](https://github.com/gfx-rs/wgpu/issues/11108) | [naga wgsl-in] Report the texture_and_sampler_let language extension | 6 | A 20-line diff that makes wgpu advertise a WGSL language feature it already supports, which fixes WebGPU CTS cases and was requested for Firefox. | Approve and queue. Land it before [#11140](https://github.com/gfx-rs/wgpu/issues/11140), and tell the [#11140](https://github.com/gfx-rs/wgpu/issues/11140) author to rebase to `1 << 6`. |
| [#10992](https://github.com/gfx-rs/wgpu/issues/10992) | fix(vulkan): don't use timeline semaphores on Imagination's proprieta… | 5 | It is approved and 10 lines, and it fixes `Device::poll` failures on Imagination's proprietary driver, a limited but real audience. | Queue it (`@mergifyio queue`). |
| [#11117](https://github.com/gfx-rs/wgpu/issues/11117) | [naga spv-out] Polyfill 16-bit integer shader I/O without `StorageInp… | 5 | A small mechanical fix for invalid SPIR-V with `SHADER_I16` I/O ([#10078](https://github.com/gfx-rs/wgpu/issues/10078)), a native-only feature with a limited audience. | Rerun CI and review; it is close to "Land as is". |
| [#11118](https://github.com/gfx-rs/wgpu/issues/11118) | [msl-out] Fix `modf`/`frexp` using incorrect type names for output | 4 | The diff is small, and without it `modf` and `frexp` on `f16` give wrong helper types on Metal and HLSL, which the CTS shows. | Review; ask for the CHANGELOG move. |
| [#10961](https://github.com/gfx-rs/wgpu/issues/10961) | Fix bitcasting packed vec3 struct field for MSL | 3 | It is a 5-line MSL fix with a snapshot test that only needs a rebase and a re-review, and it fixes a Metal compile failure for a valid shader, which has a limited audience. | Ask andyleiserson to re-review and approve, and ask IsseW to rebase. |
| [#11131](https://github.com/gfx-rs/wgpu/issues/11131) | [naga spv-out] Don't mark multisampled depth images as depth | 3 | A one-line driver workaround for pipeline creation failure on Arm Mali (r20p0), which has a limited audience. | Ask matthargett to rebase and confirm that he vouches for the change; then review. |
| [#11137](https://github.com/gfx-rs/wgpu/issues/11137) | fix(gles): honor indefinite fence waits | 3 | A contained hal change with tests that removes a safe-API panic on the GL back end, which few users run on desktop. | Review it and ask the author for the changelog line. |
| [#11168](https://github.com/gfx-rs/wgpu/issues/11168) | Fix raytracing NO_DUPLICATE_ANY_HIT_INVOCATION on metal | 1 | It has two approvals and a 20-line diff, and it fixes a flag that experimental Metal ray tracing ignores. | Queue it. |
| [#11171](https://github.com/gfx-rs/wgpu/issues/11171) | [hlsl] Just set the tracker to be initialized instead of or-ing it. | 1 | It is a one-line fix for wrong ray query results on DX12 when a shader uses one query two times, and ray queries are an experimental feature. | Ask for a CHANGELOG entry, then approve. |
| [#11181](https://github.com/gfx-rs/wgpu/issues/11181) | gles/egl: request EGL_BACK_BUFFER for Wayland windows | 0 | A one-line change that [#11062](https://github.com/gfx-rs/wgpu/issues/11062) needs to present on NVIDIA with Wayland. | Answer the author's question (Wayland only is the smaller risk) and ask for a changelog line. |

### Low effort, low importance (20)

These do not hold the release. Each is a small review; land one when a reviewer has the time: [#10600](https://github.com/gfx-rs/wgpu/issues/10600), [#10811](https://github.com/gfx-rs/wgpu/issues/10811), [#10866](https://github.com/gfx-rs/wgpu/issues/10866), [#11030](https://github.com/gfx-rs/wgpu/issues/11030), [#11064](https://github.com/gfx-rs/wgpu/issues/11064), [#11067](https://github.com/gfx-rs/wgpu/issues/11067), [#11076](https://github.com/gfx-rs/wgpu/issues/11076), [#11080](https://github.com/gfx-rs/wgpu/issues/11080), [#11103](https://github.com/gfx-rs/wgpu/issues/11103), [#11107](https://github.com/gfx-rs/wgpu/issues/11107), [#11119](https://github.com/gfx-rs/wgpu/issues/11119), [#11122](https://github.com/gfx-rs/wgpu/issues/11122), [#11141](https://github.com/gfx-rs/wgpu/issues/11141), [#11153](https://github.com/gfx-rs/wgpu/issues/11153), [#11164](https://github.com/gfx-rs/wgpu/issues/11164), [#11165](https://github.com/gfx-rs/wgpu/issues/11165), [#11166](https://github.com/gfx-rs/wgpu/issues/11166), [#11170](https://github.com/gfx-rs/wgpu/issues/11170), [#11180](https://github.com/gfx-rs/wgpu/issues/11180), [#11182](https://github.com/gfx-rs/wgpu/issues/11182).

[#10985](https://github.com/gfx-rs/wgpu/issues/10985) targets the v30 branch, not v31. It is low effort, but it waits on the v30.0.3 decision and on the `libtest-mimic` fix.

---

# Priority 1: ready PRs assigned to you (28)

### Waiting on a maintainer (17)

| PR | Title | Opened | Waiting (days) | Verdict | Next step |
|---|---|---|---|---|---|
| [#8653](https://github.com/gfx-rs/wgpu/issues/8653) | Texture format testing | 2025-12-04 | 97 | Needs a bit of work | Review the fix commits one by one, and ask Erich to dismiss his 2025 review or re-review. |
| [#10506](https://github.com/gfx-rs/wgpu/issues/10506) | Reduce Metal command-buffer memory for multi-pass encoders | 2026-09-30 | 61 | Needs a bit of work | Decide the design question (new HAL capability or Metal-local solution), and tell the author that finding 1 is a blocker. The author has not answered anything since 2026-11-05. |
| [#10438](https://github.com/gfx-rs/wgpu/issues/10438) | Add `create_render_pipeline_async` and `create_compute_pipeline_async`… | 2026-09-23 | 57 | Land as is (after a maintainer sign-off on the API shape) | Decide on the `Result`-returning async API shape. If you accept it, approve. |
| [#10778](https://github.com/gfx-rs/wgpu/issues/10778) | Make `wayland-sys`'s `dlopen` feature togglable | 2026-10-29 | 32 | Needs a lot of work | Decide whether wgpu should offer compile-time libwayland linking at all. If yes, ping the author with the "dlopen stays default at the hal level" constraint. If no, close it with that reason. |
| [#10609](https://github.com/gfx-rs/wgpu/issues/10609) | naga: Support GLSL matrix interfaces and column component access | 2026-10-13 | 21 | Needs a bit of work | Ping inner-daemons for review, or reassign. The GLSL frontend has low priority for them. |
| [#10862](https://github.com/gfx-rs/wgpu/issues/10862) | Reuse command buffer and pass trackers | 2026-11-06 | 15 | Needs a bit of work | Decide the agent-disclosure question, then let inner-daemons review. Ask rowanG077 to open his `clear` change as a PR on top of this one. |
| [#10880](https://github.com/gfx-rs/wgpu/issues/10880) | [hal vulkan] Trim command pools to what the last submission used | 2026-11-08 | 12 | Needs a bit of work | Inner-daemons or cwfitzgerald says on the thread if `command_pool_trim_window` is acceptable public API. |
| [#10890](https://github.com/gfx-rs/wgpu/issues/10890) | [deno] Expose chromium-experimental-multi-draw-indirect | 2026-11-09 | 12 | Needs a bit of work | Decide: split the encoder validation into its own PR and land it, and hold the Deno feature until wgpu's multi-draw API matches the proposal and core validates count draws. |
| [#10979](https://github.com/gfx-rs/wgpu/issues/10979) | Fix running debug builds, GPU tests and the CTS on Oculus Quest 1 (Adre… | 2026-11-18 | 12 | Needs a bit of work | Ask inner-daemons on the OOM thread if the 1.2 gate is acceptable, and ask the author to fix the description. |
| [#10981](https://github.com/gfx-rs/wgpu/issues/10981) | Prefer an 8-bit-per-channel EGL config when choosing the GLES framebuff… | 2026-11-18 | 12 | Needs a bit of work | Ask the author about configs with more than 8 bits per channel on desktop Mesa. |
| [#10985](https://github.com/gfx-rs/wgpu/issues/10985) | [v30] Fix crash on older Vulkan drivers when `poolSizeCount == 0` (back… | 2026-11-18 | 12 | Land as is | Push a branch that holds `9979b3c` to `cwfitzgerald/libtest-mimic`, rerun the MSRV job, then approve, merge to `v30`, and answer jjjsood about a 30.0.3. |
| [#10991](https://github.com/gfx-rs/wgpu/issues/10991) | [hal vulkan] Work around Adreno 5xx OpArrayLength and indirect dispatch… | 2026-11-18 | 11 | Needs a bit of work | Ask inner-daemons (requested reviewer) to say if a push-constant path in naga is acceptable before a line-by-line review. |
| [#11000](https://github.com/gfx-rs/wgpu/issues/11000) | Return a timeout instead of losing the device when the Vulkan acquire f… | 2026-11-19 | 11 | Land as is | Decide on the agent-authorship policy for this PR, and approve the workflow runs. |
| [#10990](https://github.com/gfx-rs/wgpu/issues/10990) | [naga spv-out] Initialize workgroup arrays with distributed loops | 2026-11-18 | 10 | Needs a bit of work | Decide with inner-daemons if a per-backend SPIR-V polyfill can land as a fix for devices without the extension, or if it waits for [#10456](https://github.com/gfx-rs/wgpu/issues/10456). |
| [#11038](https://github.com/gfx-rs/wgpu/issues/11038) | Keep surface contents between presents and report buffer age (DX12 dirt… | 2026-11-20 | 10 | Needs a bit of work | Compare with the `damage-present-regions` branch and post the API decision on the PR. |
| [#10957](https://github.com/gfx-rs/wgpu/issues/10957) | [naga] Implement bitcast in constant evaluator | 2026-11-14 | 9 | Needs a bit of work | Ask andyleiserson to answer szymros's two questions (restrict to spec overloads? which type in the error?), then review. |
| [#11030](https://github.com/gfx-rs/wgpu/issues/11030) | perf(vulkan): keep the framebuffers of render passes that are recorded… | 2026-11-20 | 9 | Land as is | Re-review `3498543ab` and answer the author's offer of a per-device cache. |

### Waiting on the author (11)

| PR | Title | Opened | Waiting (days) | Verdict | Next step |
|---|---|---|---|---|---|
| [#10098](https://github.com/gfx-rs/wgpu/issues/10098) | Add immediates support to WebGPU and remove `Features::IMMEDIATES` | 2026-08-18 | 73 | Needs a lot of work |  |
| [#10414](https://github.com/gfx-rs/wgpu/issues/10414) | feat(naga): support non-square cooperative matrix tiles | 2026-09-21 | 66 | Needs a bit of work |  |
| [#10838](https://github.com/gfx-rs/wgpu/issues/10838) | Fix sparse tlas instance indices | 2026-11-04 | 26 | Needs a bit of work | Ping author (skip the test on llvmpipe so CI is green; zero-buffer BLAS-input usage), then inner-daemons reviews. |
| [#9679](https://github.com/gfx-rs/wgpu/issues/9679) | Use Metal ICBs for multi-draw indirect count | 2026-06-15 | 24 | Needs a bit of work | Ask the author to rebase, then re-review the Deno-free diff (cwfitzgerald). |
| [#10821](https://github.com/gfx-rs/wgpu/issues/10821) | Release the acquired surface texture when the device is lost | 2026-11-03 | 21 | Needs a bit of work (leaning to close) | Decide with inner-daemons and sagudev whether the earlier release alone is worth a merge. If yes, ask for the CHANGELOG line and merge; if not, close. |
| [#9295](https://github.com/gfx-rs/wgpu/issues/9295) | fix(naga/spv): emit layoutless types for Workgroup storage class variab… | 2026-03-24 | 18 | Needs a lot of work | Ask kvark to take [#10928](https://github.com/gfx-rs/wgpu/issues/10928)'s commit into [#9295](https://github.com/gfx-rs/wgpu/issues/9295) and then fix the mesh wrapper and add a `ptr<workgroup, S>` test. Close [#10928](https://github.com/gfx-rs/wgpu/issues/10928) after that. If kvark does not answer, inner-daemons can adopt [#10928](https://github.com/gfx-rs/wgpu/issues/10928). |
| [#10596](https://github.com/gfx-rs/wgpu/issues/10596) | Support BF16 type storage and cooperative matrix operations | 2026-10-12 | 17 | Needs a bit of work |  |
| [#10860](https://github.com/gfx-rs/wgpu/issues/10860) | fix(metal): select modern shader language profiles on watchOS | 2026-11-05 | 14 | Needs a bit of work | Ask the author to rebase and to answer the indirect-dispatch evidence question. Decide if the watchOS policy issue blocks this PR (inner-daemons said it does not). |
| [#10591](https://github.com/gfx-rs/wgpu/issues/10591) | [core] avoid allocation for single-region texture copies | 2026-10-12 | 10 | Needs a bit of work | None until the author answers. If no numbers come, close the PR. |
| [#10800](https://github.com/gfx-rs/wgpu/issues/10800) | Fix [#10736](https://github.com/gfx-rs/wgpu/issues/10736) by removing the wg_memory_sizes logic | 2026-11-01 | 10 | Needs a bit of work | Ask matthargett to retest the head `44d19fc4a` on A10X, and treat [#11046](https://github.com/gfx-rs/wgpu/issues/11046) as a blocker for this PR. |
| [#10901](https://github.com/gfx-rs/wgpu/issues/10901) | Naga coop store emit | 2026-11-10 | 10 | Needs a bit of work | Ask Sandvoxel to make abstract-integer strides `u32` (finding 1); after that, approve. |

---

# Priority 2: ready PRs by other people, not assigned to you (93)

### Waiting on a maintainer (73)

| PR | Title | Opened | Waiting (days) | Assignee | Verdict | Next step |
|---|---|---|---|---|---|---|
| [#10694](https://github.com/gfx-rs/wgpu/issues/10694) | fix(wgsl-in): NotInScope error for `rayQueryGenerateIntersection` argum… | 2026-10-21 | 40 | jimblandy | Land as is | Merge (rerun the SPIR-V validate job, then approve and queue) |
| [#10600](https://github.com/gfx-rs/wgpu/issues/10600) | refactor(naga spv-out): Add wrapped function preamble helper | 2026-10-12 | 35 | jimblandy | Land as is | Ask jimblandy to review; the code compiles on trunk and CI is green. |
| [#10731](https://github.com/gfx-rs/wgpu/issues/10731) | fix(metal): Work around legacy Intel compute compiler failures | 2026-10-26 | 35 | andyleiserson | Needs a lot of work | Decide whether wgpu supports OCLP-only Intel compiler workarounds in naga/hal at all. If not, close [#10731](https://github.com/gfx-rs/wgpu/issues/10731) and [#10743](https://github.com/gfx-rs/wgpu/issues/10743) with that reason. If yes, ping andyleiserson to review, with the scoping notes above. |
| [#10743](https://github.com/gfx-rs/wgpu/issues/10743) | fix(metal): Cache Intel workgroup-size compiler probes | 2026-10-26 | 35 | andyleiserson | Needs a lot of work (blocked on [#10731](https://github.com/gfx-rs/wgpu/issues/10731)) | Ask the author to fold [#10743](https://github.com/gfx-rs/wgpu/issues/10743) into [#10731](https://github.com/gfx-rs/wgpu/issues/10731) (same decision gate as [#10731](https://github.com/gfx-rs/wgpu/issues/10731)). |
| [#10750](https://github.com/gfx-rs/wgpu/issues/10750) | Add opt-in static HDR metadata submission for Vulkan surfaces | 2026-10-27 | 34 | jimblandy | Needs a lot of work | Decide whether to accept a fully agentic PR with this API shape. If not, close it and point the author to a design issue. |
| [#10697](https://github.com/gfx-rs/wgpu/issues/10697) | feat(naga, wgsl): Add `rayQueryGetCurrentTMax` function for ray queries | 2026-10-22 | 33 | jimblandy | Needs a bit of work | Decide whether `rayQueryGetCurrentTMax` is an API we want in the `wgpu_ray_query` extension (and ping jimblandy, who is assigned) |
| [#10597](https://github.com/gfx-rs/wgpu/issues/10597) | naga: make Handle::from_usize public | 2026-10-12 | 30 | jimblandy, inner-daemons | Needs a bit of work | Ask jimblandy to decide yes or no in [#10088](https://github.com/gfx-rs/wgpu/issues/10088) with the use case from 2026-10-31; close the PR if the answer is no. |
| [#10812](https://github.com/gfx-rs/wgpu/issues/10812) | [core] Add child texture concept that shares underlying data and subset… | 2026-11-02 | 28 | teoxoy | Needs a lot of work | Ping teoxoy to post the design feedback, starting with the double-free (old finding 1). |
| [#10873](https://github.com/gfx-rs/wgpu/issues/10873) | Plumbing for external textures in SPIR-V backend | 2026-11-06 | 24 | jimblandy | Needs a bit of work | Assign a reviewer (for example, inner-daemons or the maintainer). |
| [#10287](https://github.com/gfx-rs/wgpu/issues/10287) | [metal] fix BLAS transform layout, duplicate-intersection flag and ray… | 2026-09-08 | 10 | none | Needs a bit of work | Land [#11168](https://github.com/gfx-rs/wgpu/issues/11168) first, then ask acoliver to rebase and drop the duplicate-flag change; ask Vecvec to review the transform and culling fixes. |
| [#10288](https://github.com/gfx-rs/wgpu/issues/10288) | [naga] fix validator panic on non-constant indexing of acceleration str… | 2026-09-08 | 10 | none | Needs a bit of work | Review the 6-line analyzer change and the Vulkan capability line; decide on the agent-disclosure policy for the acoliver PRs. |
| [#10292](https://github.com/gfx-rs/wgpu/issues/10292) | [metal] synchronize acceleration structure builds with a seeded fence | 2026-09-09 | 10 | Vecvec | Needs a bit of work | Ask Vecvec to review and to confirm whether his phone race is the separate-command-buffer case; then close [#9645](https://github.com/gfx-rs/wgpu/issues/9645) in favour of this PR. |
| [#11034](https://github.com/gfx-rs/wgpu/issues/11034) | [naga spv-out] Emit explicit layout decorations only on buffer types | 2026-11-20 | 10 | jimblandy | Needs a bit of work | Decide that this PR is the first step for [#7696](https://github.com/gfx-rs/wgpu/issues/7696) (see the note below), and ask hem4arya to rebase and add the payload address spaces. |
| [#10811](https://github.com/gfx-rs/wgpu/issues/10811) | [naga msl-out] Fix clip distances in mesh shader vertex outputs | 2026-11-02 | 9 | none | Land as is | Review the 25-line change; ask for a rebase. |
| [#11040](https://github.com/gfx-rs/wgpu/issues/11040) | fix(naga hlsl-out): Don't generate duplicate image query functions | 2026-11-21 | 9 | none | Needs a bit of work | Review, and ask the author to extend the normalization to storage formats that share an HLSL type. |
| [#11042](https://github.com/gfx-rs/wgpu/issues/11042) | Msl const explicit padding | 2026-11-21 | 9 | none | Needs a bit of work | Ask the author to bound the padding output and limit it to `constant` initializers. |
| [#11043](https://github.com/gfx-rs/wgpu/issues/11043) | Msl inline matrix const refs | 2026-11-21 | 9 | none | Land as is | Decide if the fix belongs in the MSL backend or in the SPIR-V frontend; if the backend is acceptable, approve after the rebase. |
| [#11044](https://github.com/gfx-rs/wgpu/issues/11044) | fix(naga): limit inlined function size in validator | 2026-11-21 | 9 | none | Land as is | Decide the limit value, then approve. |
| [#11045](https://github.com/gfx-rs/wgpu/issues/11045) | Make GLSL writer API match other backend APIs more closely | 2026-11-21 | 9 | none | Land as is | Decide if this API break goes into v31; if yes, approve. |
| [#11047](https://github.com/gfx-rs/wgpu/issues/11047) | fix(naga): const-evaluate casts from f64, i64 and u64 | 2026-11-21 | 9 | none | Land as is | Review and ask for a rebase. Land it in either order with [#11124](https://github.com/gfx-rs/wgpu/issues/11124) (only `CHANGELOG.md` conflicts between them). |
| [#11062](https://github.com/gfx-rs/wgpu/issues/11062) | fix(gles): present and use compute shaders with NVIDIA on X11 | 2026-11-21 | 9 | none | Needs a bit of work | Decide to take the version change from this PR and close [#11167](https://github.com/gfx-rs/wgpu/issues/11167), then ask for a PRIME-laptop test or accept the risk. |
| [#11063](https://github.com/gfx-rs/wgpu/issues/11063) | feat(dx12, hlsl-out): Support `clip-distances` on DX12 | 2026-11-21 | 9 | none | Land as is | Ping ErichDonGubler for the requested review; ask the limit-bucket owner to confirm the `UPLEVEL` change. |
| [#11064](https://github.com/gfx-rs/wgpu/issues/11064) | feat(gles, glsl-out): Support `clip-distances` on WebGL2 | 2026-11-21 | 9 | none | Land as is | Ping ErichDonGubler; ask the author for a manual browser check (Chrome has the extension) if no CI job covers it. |
| [#11065](https://github.com/gfx-rs/wgpu/issues/11065) | vulkan: align VK_EXT_memory_budget checks with gpu-allocator | 2026-11-21 | 9 | none | Needs a bit of work | Assign a Vulkan hal reviewer (inner-daemons or teoxoy); it is the only open fix for [#9745](https://github.com/gfx-rs/wgpu/issues/9745). |
| [#11067](https://github.com/gfx-rs/wgpu/issues/11067) | tests: set acceleration structure limits in BLAS/TLAS OOM tests | 2026-11-21 | 9 | none | Land as is | Review and merge (one file, 6 lines). |
| [#11069](https://github.com/gfx-rs/wgpu/issues/11069) | [dx12] Free intermediate copy buffers through the allocator | 2026-11-21 | 9 | none | Land as is | Approve. |
| [#11048](https://github.com/gfx-rs/wgpu/issues/11048) | Clean up naga WGSL enable extensions file | 2026-11-21 | 8 | none | Land as is | Ask ErichDonGubler about [#8237](https://github.com/gfx-rs/wgpu/issues/8237)'s use of `UnimplementedEnableExtension`, then review. |
| [#11071](https://github.com/gfx-rs/wgpu/issues/11071) | [hal/dx12] Use native pointer alignment for pipeline stream subobjects | 2026-11-22 | 8 | none | Needs a bit of work | Decide on the agent policy for this PR; the code itself can land. |
| [#11073](https://github.com/gfx-rs/wgpu/issues/11073) | HLSL/MSL: fix some mesh/task shader inputs used incorrectly with nested… | 2026-11-22 | 8 | none | Land as is | Ask the author to check the self-review box, then review. |
| [#11075](https://github.com/gfx-rs/wgpu/issues/11075) | [hal] Don't reprocess overrides that wgpu-core already resolved | 2026-11-22 | 8 | none | Close | Comment that `process_overrides` already borrows on the second call (pipeline_constants.rs:98) and ask inner-daemons to close the PR or show the clone in a profile. |
| [#11076](https://github.com/gfx-rs/wgpu/issues/11076) | [naga-types, wgpu-core-remote] Enable `allow_attributes` and `allow_att… | 2026-11-22 | 8 | none | Land as is | Approve. |
| [#11081](https://github.com/gfx-rs/wgpu/issues/11081) | naga: enforce callee ordering on Statement::Call during handle validati… | 2026-11-22 | 8 | inner-daemons | Land as is | Approve and queue. It does not depend on [#11088](https://github.com/gfx-rs/wgpu/issues/11088). |
| [#11080](https://github.com/gfx-rs/wgpu/issues/11080) | Add flags for tlas instances | 2026-11-22 | 7 | none | Needs a bit of work | Approve after the small fixes, and decide the landing order with [#11078](https://github.com/gfx-rs/wgpu/issues/11078). |
| [#11088](https://github.com/gfx-rs/wgpu/issues/11088) | [naga/glsl-in] Topologically sort `Module::functions` and reject static… | 2026-11-23 | 7 | none | Needs a bit of work | Review after [#11081](https://github.com/gfx-rs/wgpu/issues/11081) or with it; they touch different files and can land in either order. |
| [#11090](https://github.com/gfx-rs/wgpu/issues/11090) | Address the first instance offset being misused | 2026-11-23 | 7 | none | Land as is | Approve and queue; it is a high-impact DX12 fix with a collaborator approval and a third-party confirmation. |
| [#11101](https://github.com/gfx-rs/wgpu/issues/11101) | fix(core): skip the redundant surface transition at present | 2026-11-23 | 7 | none | Needs a bit of work | Review the 19-line diff against finding 1 and ask the author for the test. |
| [#11103](https://github.com/gfx-rs/wgpu/issues/11103) | fix(core): Fix typo in blend factor error message | 2026-11-23 | 7 | none | Land as is | Approve. |
| [#11077](https://github.com/gfx-rs/wgpu/issues/11077) | Indirect trace rays | 2026-11-22 | 6 | none | Needs a bit of work | Ask Vecvec to re-review (the blocking item is fixed) and to say whether the compute-pass validation is acceptable. |
| [#11107](https://github.com/gfx-rs/wgpu/issues/11107) | [wgpu-core] Enable `allow_attributes` and `allow_attributes_without_rea… | 2026-11-24 | 6 | none | Land as is | Approve. |
| [#11108](https://github.com/gfx-rs/wgpu/issues/11108) | [naga wgsl-in] Report the texture_and_sampler_let language extension | 2026-11-24 | 6 | none | Land as is | Approve and queue. Land it before [#11140](https://github.com/gfx-rs/wgpu/issues/11140), and tell the [#11140](https://github.com/gfx-rs/wgpu/issues/11140) author to rebase to `1 << 6`. |
| [#10992](https://github.com/gfx-rs/wgpu/issues/10992) | fix(vulkan): don't use timeline semaphores on Imagination's proprietary… | 2026-11-19 | 5 | none | Land as is | Queue it (`@mergifyio queue`). |
| [#11117](https://github.com/gfx-rs/wgpu/issues/11117) | [naga spv-out] Polyfill 16-bit integer shader I/O without `StorageInput… | 2026-11-25 | 5 | none | Needs a bit of work | Rerun CI and review; it is close to "Land as is". |
| [#11119](https://github.com/gfx-rs/wgpu/issues/11119) | [naga wgsl-in] Report `@group`/`@binding` on non-`var` declarations | 2026-11-25 | 5 | none | Land as is | Review; ask for a rebase. |
| [#11118](https://github.com/gfx-rs/wgpu/issues/11118) | [msl-out] Fix `modf`/`frexp` using incorrect type names for output | 2026-11-25 | 4 | none | Needs a bit of work | Review; ask for the CHANGELOG move. |
| [#11123](https://github.com/gfx-rs/wgpu/issues/11123) | fix(core): Validate all cmdbufs before deferred query set resolution | 2026-11-26 | 4 | none | Land as is | Approve. |
| [#11124](https://github.com/gfx-rs/wgpu/issues/11124) | [naga] Reject out-of-range `f16` conversions in const-expressions | 2026-11-26 | 4 | none | Needs a bit of work | Ask the author for the spec range check and the template sections. Land it in either order with [#11047](https://github.com/gfx-rs/wgpu/issues/11047) (only `CHANGELOG.md` conflicts between them). |
| [#10725](https://github.com/gfx-rs/wgpu/issues/10725) | fix(metal): Probe MSL support and add version controls | 2026-10-26 | 3 | andyleiserson | Needs a lot of work | Tell the author (or ask andyleiserson to tell the author) the result of the maintainers meeting of 2026-11-18. The proposal of 2026-11-16 also answers part of [#10731](https://github.com/gfx-rs/wgpu/issues/10731) and [#10743](https://github.com/gfx-rs/wgpu/issues/10743). |
| [#10961](https://github.com/gfx-rs/wgpu/issues/10961) | Fix bitcasting packed vec3 struct field for MSL | 2026-11-15 | 3 | inner-daemons, andyleiserson | Needs a bit of work (rebase, then a member approval) | Ask andyleiserson to re-review and approve, and ask IsseW to rebase. |
| [#11131](https://github.com/gfx-rs/wgpu/issues/11131) | [naga spv-out] Don't mark multisampled depth images as depth | 2026-11-27 | 3 | none | Needs a bit of work | Ask matthargett to rebase and confirm that he vouches for the change; then review. |
| [#11132](https://github.com/gfx-rs/wgpu/issues/11132) | [naga spv-out] Don't give types that contain a bool a layout | 2026-11-27 | 3 | none | Close | Tell matthargett that [#11034](https://github.com/gfx-rs/wgpu/issues/11034) covers this bug (except task payloads), and ask him to test [#11034](https://github.com/gfx-rs/wgpu/issues/11034) on the Mali-G52. |
| [#11133](https://github.com/gfx-rs/wgpu/issues/11133) | [hal vulkan] Work around Mali r20 zero-sized dispatch, depth-stencil la… | 2026-11-27 | 3 | none | Needs a bit of work | Tell the author to renumber against [#10991](https://github.com/gfx-rs/wgpu/issues/10991), then request a Vulkan hal review. |
| [#11137](https://github.com/gfx-rs/wgpu/issues/11137) | fix(gles): honor indefinite fence waits | 2026-11-27 | 3 | none | Needs a bit of work | Review it and ask the author for the changelog line. |
| [#11141](https://github.com/gfx-rs/wgpu/issues/11141) | [naga] Enable `allow_attributes` and `allow_attributes_without_reason`… | 2026-11-28 | 2 | none | Land as is | Approve. |
| [#11155](https://github.com/gfx-rs/wgpu/issues/11155) | [naga] Implement wgpu_int64 enable extension | 2026-11-28 | 2 | none | Needs a bit of work | Decide whether to gate `i64`/`u64` for v31. If yes, land [#11048](https://github.com/gfx-rs/wgpu/issues/11048) first and ask the author to rebase and rewrite the description. |
| [#11157](https://github.com/gfx-rs/wgpu/issues/11157) | naga: read GLSL.std.450 integer ops with the opcode's signedness in spv… | 2026-11-28 | 2 | none | Needs a bit of work | Decide if the agent-written PR is acceptable; if yes, review the 80-line change. |
| [#10875](https://github.com/gfx-rs/wgpu/issues/10875) | metal: Lose the device when a command buffer fails | 2026-11-07 | 1 | andyleiserson | Needs a bit of work | Decide whether the iOS background-execution error loses the device, and ask andyleiserson to review [#11169](https://github.com/gfx-rs/wgpu/issues/11169) first. |
| [#11078](https://github.com/gfx-rs/wgpu/issues/11078) | Raytracing acceleration structure refits | 2026-11-22 | 1 | none | Land as is | Ask Vecvec (requested reviewer, ray tracing owner) to review the API shape first, before a line review of the 1334-line test. |
| [#11128](https://github.com/gfx-rs/wgpu/issues/11128) | Add a safe import of a linear DMA-buf plane as a read-only texture | 2026-11-26 | 1 | none | Needs a lot of work | Cwfitzgerald confirms inner-daemons' position on the safety claim, so the author does not rework in the wrong direction. |
| [#11129](https://github.com/gfx-rs/wgpu/issues/11129) | core: lazily initialize default external texture parameters | 2026-11-26 | 1 | none | Needs a bit of work | Ask simzy39 to check the self-review box or say which parts they do not vouch for. |
| [#11130](https://github.com/gfx-rs/wgpu/issues/11130) | hal(dx12): separate transient and general suballocation pools | 2026-11-26 | 1 | none | Needs a bit of work | Post the decision on the two-pool design. |
| [#11153](https://github.com/gfx-rs/wgpu/issues/11153) | tests: accept usable Suboptimal frames after surface reconfiguration | 2026-11-28 | 1 | none | Land as is | Approve. |
| [#11164](https://github.com/gfx-rs/wgpu/issues/11164) | fix(naga): parse `--` in expressions as two minus signs | 2026-11-29 | 1 | none | Land as is | Review; ask for a rebase. |
| [#11165](https://github.com/gfx-rs/wgpu/issues/11165) | fix(naga): let `const_assert` conditions accepts parenthesized subexpre… | 2026-11-29 | 1 | none | Land as is | Approve after the rebase. |
| [#11166](https://github.com/gfx-rs/wgpu/issues/11166) | [naga] Enable `allow_attributes` and `allow_attributes_without_reason`… | 2026-11-29 | 1 | none | Needs a bit of work | Ask atorcam102 to use the `msl_out` alias. |
| [#11167](https://github.com/gfx-rs/wgpu/issues/11167) | gles/egl: request the newest desktop GL version | 2026-11-29 | 1 | none | Close | Close in favor of [#11062](https://github.com/gfx-rs/wgpu/issues/11062), with thanks; the author offered this. |
| [#11168](https://github.com/gfx-rs/wgpu/issues/11168) | Fix raytracing NO_DUPLICATE_ANY_HIT_INVOCATION on metal | 2026-11-29 | 1 | none | Land as is | Queue it. |
| [#11169](https://github.com/gfx-rs/wgpu/issues/11169) | Complete outstanding work when the hal reports device loss during poll | 2026-11-29 | 1 | none | Needs a bit of work | Ask the author to rebase, then ask andyleiserson to review, since he asked for the split. |
| [#10676](https://github.com/gfx-rs/wgpu/issues/10676) | [naga] Check out-of-bounds `let` indices at runtime instead of rejectin… | 2026-10-20 | 0 | jimblandy | Needs a bit of work | Review the PR yourself or assign a naga back-end reviewer (teoxoy or jimblandy; jimblandy is assigned and was pinged on 2026-11-30). Tell the author to fix finding 5. |
| [#11104](https://github.com/gfx-rs/wgpu/issues/11104) | [naga/spv-out] Emit FPRoundingMode RTE on direct f16 storage stores | 2026-11-23 | 0 | none | Close | Reply with the decision. The recommendation is to close, in agreement with inner-daemons. |
| [#11120](https://github.com/gfx-rs/wgpu/issues/11120) | feat(remote): prepare Firefox raytracing enablement by remoting experim… | 2026-11-25 | 0 | none | Needs a lot of work | Reply that the ownership validation (the part removed on 2026-11-30) is a precondition, not a separate topic, and ask for an unsafe opt-in instead of a safe instance flag; loop in a Firefox WebGPU maintainer. |
| [#11180](https://github.com/gfx-rs/wgpu/issues/11180) | Fix performance decrease with dynamically indexed const arrays on glsl… | 2026-11-30 | 0 | none | Needs a bit of work | Tell the author that the approach is acceptable and ask for the test. |
| [#11181](https://github.com/gfx-rs/wgpu/issues/11181) | gles/egl: request EGL_BACK_BUFFER for Wayland windows | 2026-11-30 | 0 | none | Needs a bit of work | Answer the author's question (Wayland only is the smaller risk) and ask for a changelog line. |
| [#11182](https://github.com/gfx-rs/wgpu/issues/11182) | [tests, deno_webgpu, benches, naga-test, xtask] Enable `allow_attribute… | 2026-11-30 | 0 | none | Land as is | Approve. |

### Waiting on the author (20)

| PR | Title | Opened | Waiting (days) | Assignee | Verdict | Next step |
|---|---|---|---|---|---|---|
| [#9645](https://github.com/gfx-rs/wgpu/issues/9645) | [metal] synchronize acceleration structure builds using fences | 2026-06-04 | 160 | Vecvec | Close | Ask Vecvec to review [#10292](https://github.com/gfx-rs/wgpu/issues/10292) and to say if the phone race is the separate-command-buffer case. Close this PR when [#10292](https://github.com/gfx-rs/wgpu/issues/10292) lands, with thanks to jtbirdsell. |
| [#10629](https://github.com/gfx-rs/wgpu/issues/10629) | Vulkan multi-planar DMA-buf import support | 2026-10-15 | 46 | jimblandy | Needs a bit of work | Ping author (is it ready for review? add the tests). |
| [#9940](https://github.com/gfx-rs/wgpu/issues/9940) | fix(naga): Additional cases of vector flattening | 2026-07-24 | 40 | jimblandy | Needs a bit of work | Ping author (andyleiserson) on jimblandy's two 2026-10-21 threads. |
| [#10515](https://github.com/gfx-rs/wgpu/issues/10515) | Fix support for Emscripten (v6.0.10+) by making it use `web-sys` | 2026-10-02 | 34 | ErichDonGubler | Needs a lot of work | Ping author. Ask whether they plan option 1. If not, close it in favour of a maintainer or community PR (DouglasDwyer has a prototype branch; grovesNL prototyped option 1). |
| [#10796](https://github.com/gfx-rs/wgpu/issues/10796) | fix(hlsl-out): handle overflowing storage buffer offsets | 2026-10-31 | 21 | inner-daemons | Needs a bit of work | Ask the author to rebase and answer the inline comment; mention finding 1 as a follow-up. |
| [#10661](https://github.com/gfx-rs/wgpu/issues/10661) | naga: Fix process_overrides panic on anonymous overrides | 2026-10-18 | 14 | jimblandy | Needs a bit of work | Ping author (SAY-5) about the requested snapshot test. If the author does not reply, take over (the change is about 50 lines). |
| [#10289](https://github.com/gfx-rs/wgpu/issues/10289) | [metal] advertise extended vertex formats and acceleration structure bi… | 2026-09-08 | 5 | Vecvec | Needs a bit of work | None for the maintainer until acoliver splits the PR; then Vecvec decides on the vertex formats with matthargett's device results. |
| [#11140](https://github.com/gfx-rs/wgpu/issues/11140) | [naga wgsl-in] Implement the `swizzle_assignment` language extension | 2026-11-27 | 3 | none | Needs a bit of work | Ask the author for the LLM Use section and the self-review box; then assign a naga reviewer. |
| [#11134](https://github.com/gfx-rs/wgpu/issues/11134) | [deno] Don't panic on a lost device, and resolve device.lost after dest… | 2026-11-27 | 2 | none | Needs a bit of work | Tell the author that [#11169](https://github.com/gfx-rs/wgpu/issues/11169) completes the callbacks in wgpu-core, and ask him to rebase on it and follow sagudev's comment. |
| [#11091](https://github.com/gfx-rs/wgpu/issues/11091) | fix: return a SPIR-V writer error for unsupported pointer arguments | 2026-11-23 | 1 | none | Needs a lot of work | Wait for the rework; ask for the agent-disclosure boxes at the same time. |
| [#11122](https://github.com/gfx-rs/wgpu/issues/11122) | vulkan: request VK_KHR_portability_enumeration on all platforms | 2026-11-25 | 1 | inner-daemons | Needs a bit of work | Ask inner-daemons if finding 1 changes the approval, and ask the author for the fmt fix. |
| [#11135](https://github.com/gfx-rs/wgpu/issues/11135) | [hal vulkan] Fail the pipeline, not the device, when the driver rejects… | 2026-11-27 | 1 | none | Needs a bit of work | Ask the author to fix the dead-code error, then ping inner-daemons, who agreed that pipeline rejection should fail only the pipeline. |
| [#11152](https://github.com/gfx-rs/wgpu/issues/11152) | hal(dx12): return allocations when resource creation fails | 2026-11-28 | 1 | none | Needs a bit of work | Ask the author to fix the test under `internal_error_panic` and to make the fixture smaller. |
| [#11170](https://github.com/gfx-rs/wgpu/issues/11170) | Ray query tests | 2026-11-29 | 1 | none | Needs a bit of work | Ask Vecvec to drop `using_minimum_supported_ray_tracing_pipeline_values()` so that the test runs on Metal and DX12. |
| [#11171](https://github.com/gfx-rs/wgpu/issues/11171) | [hlsl] Just set the tracker to be initialized instead of or-ing it. | 2026-11-29 | 1 | none | Needs a bit of work | Ask for a CHANGELOG entry, then approve. |
| [#9876](https://github.com/gfx-rs/wgpu/issues/9876) | Query Subgroup Size on Metal | 2026-07-15 | 0 | teoxoy | Needs a bit of work | Decide with teoxoy if the query needs a feature, then tell the author. teoxoy is the reviewer; jimblandy does not need to review. |
| [#10775](https://github.com/gfx-rs/wgpu/issues/10775) | feat(hal/dx12): Extension to restrict enumeration to a specific adapter… | 2026-10-28 | 0 | jimblandy, teoxoy | Needs a bit of work (a design decision is open; the code is in good shape) | Tell andyleiserson and teoxoy which safety mechanism to use (dedicated token or unsafe `set`), so that the thread can close. |
| [#10831](https://github.com/gfx-rs/wgpu/issues/10831) | Fix truncated trace playback ([#1620](https://github.com/gfx-rs/wgpu/issues/1620)) | 2026-11-03 | 0 | andyleiserson | Needs a bit of work. Policy question first. | Decide the agent-account question. Then ask the author to make the record-separator change. |
| [#10866](https://github.com/gfx-rs/wgpu/issues/10866) | Detach GLES renderbuffers when reusing draw framebuffers | 2026-11-06 | 0 | teoxoy | Needs a bit of work | None for you. teoxoy has the PR. Wait for the author, then re-queue. |
| [#11049](https://github.com/gfx-rs/wgpu/issues/11049) | [core] Apply default feature level on features and limits | 2026-11-21 | 0 | teoxoy | Needs a bit of work | Ask sagudev to answer teoxoy's comment with a concrete rule for the native-only limits, and to include `max_non_sampler_bindings` in it. |

---

# Priority 3: all other items

## Your own PRs

| PR | State | Next step |
|---|---|---|
| [#10959](https://github.com/gfx-rs/wgpu/issues/10959) | Indirect draw validation panic on noop. Approved by andyleiserson on 2026-11-16, CI green | Queue it. His question about where the test lives has no reply. |
| [#11051](https://github.com/gfx-rs/wgpu/issues/11051) (draft) | Multiview load and store operations only on masked layers. CI green. Has conflicts. The DX12 part is only compile-checked | Rebase and undraft. Tell inner-daemons which of [#11051](https://github.com/gfx-rs/wgpu/issues/11051) and [#10804](https://github.com/gfx-rs/wgpu/issues/10804) has the layer tracking. High importance. |
| [#11052](https://github.com/gfx-rs/wgpu/issues/11052) (draft) | Keep indirect validation flags out of the offset words; a workaround for a Metal compiler bug on M5 GPUs. CI green | Run it on the M5 machine, then undraft. |
| [#11053](https://github.com/gfx-rs/wgpu/issues/11053) (draft) | macOS test expectations for macOS 27 and MoltenVK 1.4.2. CI green | Undraft; one review. |
| [#11109](https://github.com/gfx-rs/wgpu/issues/11109) (draft) | Switch CI to Blacksmith runners. Has conflicts. The head is a "DEBUG: cache-hot test (do not merge)" commit | nazar-pc asked that forks keep the GitHub runners (use Blacksmith only if the owner is `gfx-rs`); you agreed, and the change is not in the PR. |
| [#10983](https://github.com/gfx-rs/wgpu/issues/10983) (draft) | Changelog fragment tooling. CI green | Self-review, check the box, mark it ready. Can land before v31. |
| [#10984](https://github.com/gfx-rs/wgpu/issues/10984) (draft) | Switch to changelog fragments after v31. Mac CI red from a Metal poll timeout (infrastructure) | After v31 and [#10983](https://github.com/gfx-rs/wgpu/issues/10983). |
| [#10354](https://github.com/gfx-rs/wgpu/issues/10354) (draft) | `debug_printf_output` times out on Mac aarch64 Metal | Skip or expect the test on Metal. Waits on [#9389](https://github.com/gfx-rs/wgpu/issues/9389). |
| [#9794](https://github.com/gfx-rs/wgpu/issues/9794), [#9853](https://github.com/gfx-rs/wgpu/issues/9853), [#10396](https://github.com/gfx-rs/wgpu/issues/10396) (drafts) | Stalled | [#10396](https://github.com/gfx-rs/wgpu/issues/10396) has the empty template description. |

## Drafts assigned to you (2)

| PR | State | Recommended action |
|---|---|---|
| [#10016](https://github.com/gfx-rs/wgpu/issues/10016) | Stalled since 2026-09-27 | Decide whether the Vulkan memory model is split out (inner-daemons wants it split, kvark does not). |
| [#9053](https://github.com/gfx-rs/wgpu/issues/9053) | The branch has 4 commits, one of them for `TextureDescriptor`, as you asked. Has conflicts | Ask the author to answer your review of 2026-08-14 and to rebase. The 12 findings were not checked again. [#11089](https://github.com/gfx-rs/wgpu/issues/11089) is stacked on it. |

## Other drafts (41)

**Close to ready; ask the author to undraft (7):** [#11037](https://github.com/gfx-rs/wgpu/issues/11037) (vector flattening in the front ends; high importance, see "Must land"), [#11058](https://github.com/gfx-rs/wgpu/issues/11058) (HLSL `matCx2` miscompile, [#10658](https://github.com/gfx-rs/wgpu/issues/10658); the smallest fix of the naga stack that can land alone), [#11079](https://github.com/gfx-rs/wgpu/issues/11079) (GLSL reflection refactor; review it with [#11045](https://github.com/gfx-rs/wgpu/issues/11045)), [#10409](https://github.com/gfx-rs/wgpu/issues/10409) (the root of the naga pass stack; after [#11045](https://github.com/gfx-rs/wgpu/issues/11045)), [#9512](https://github.com/gfx-rs/wgpu/issues/9512) (approved by andyleiserson in May; has a conflict), [#9909](https://github.com/gfx-rs/wgpu/issues/9909) (two approvals; CI red; needs a rebase), [#10790](https://github.com/gfx-rs/wgpu/issues/10790) (dx12 driver-reported size; decide if the `texture_from_raw` signature change is acceptable).

**Need your decision (13):**
- [#8480](https://github.com/gfx-rs/wgpu/issues/8480): is `set_web_canvas_size` the accepted API?
- [#8849](https://github.com/gfx-rs/wgpu/issues/8849): do you want an `AnyError`-style wrapper?
- [#8954](https://github.com/gfx-rs/wgpu/issues/8954): which Metal import fix? kvark was asked and did not answer.
- [#9353](https://github.com/gfx-rs/wgpu/issues/9353): opt-in flag for explicit passthrough binding indices, or wait for precompiled shaders?
- [#9809](https://github.com/gfx-rs/wgpu/issues/9809): `WriteOnly` volatile writes without `const fn`?
- [#9888](https://github.com/gfx-rs/wgpu/issues/9888): policy on repro examples that CI cannot run.
- [#9975](https://github.com/gfx-rs/wgpu/issues/9975): does the CTS time budget allow it?
- [#10355](https://github.com/gfx-rs/wgpu/issues/10355): an inline pass in naga (stacked on [#10409](https://github.com/gfx-rs/wgpu/issues/10409)).
- [#10804](https://github.com/gfx-rs/wgpu/issues/10804): multiview fixes; choose between it and your [#11051](https://github.com/gfx-rs/wgpu/issues/11051) for the per-layer initialization. CI red, has conflicts.
- [#10852](https://github.com/gfx-rs/wgpu/issues/10852): accept a new download action and Mergify retry change, or ask for a smaller PR?
- [#11054](https://github.com/gfx-rs/wgpu/issues/11054): WGSL parse error tests as snapshot files; the author calls it a proposal.
- [#11106](https://github.com/gfx-rs/wgpu/issues/11106): drop-based hal wrappers in wgpu-core against resource leaks ([#10159](https://github.com/gfx-rs/wgpu/issues/10159)); the author asks for a design answer first.
- [#11173](https://github.com/gfx-rs/wgpu/issues/11173): about 14000 changed lines for implicit-layout SPIR-V types by an outside contributor, with no design discussion and no agent-disclosure boxes. Ask for a design issue and a split.

**Ping the author (7):** [#9023](https://github.com/gfx-rs/wgpu/issues/9023), [#9380](https://github.com/gfx-rs/wgpu/issues/9380), [#9485](https://github.com/gfx-rs/wgpu/issues/9485), [#9894](https://github.com/gfx-rs/wgpu/issues/9894), [#10008](https://github.com/gfx-rs/wgpu/issues/10008), [#10282](https://github.com/gfx-rs/wgpu/issues/10282), [#10774](https://github.com/gfx-rs/wgpu/issues/10774).

**Nothing to do (14):** [#9843](https://github.com/gfx-rs/wgpu/issues/9843) and [#11056](https://github.com/gfx-rs/wgpu/issues/11056) (experiments that the author does not want merged), [#9863](https://github.com/gfx-rs/wgpu/issues/9863) (blocked upstream), [#10304](https://github.com/gfx-rs/wgpu/issues/10304) (the author splits it), [#10403](https://github.com/gfx-rs/wgpu/issues/10403) (waits on a glow release), [#10783](https://github.com/gfx-rs/wgpu/issues/10783) (waits on [gpuweb/cts#4723](https://github.com/gpuweb/cts/issues/4723)), [#10803](https://github.com/gfx-rs/wgpu/issues/10803), [#10806](https://github.com/gfx-rs/wgpu/issues/10806), [#10673](https://github.com/gfx-rs/wgpu/issues/10673) (the author made it a draft until [#10800](https://github.com/gfx-rs/wgpu/issues/10800) lands), [#11046](https://github.com/gfx-rs/wgpu/issues/11046) (zero-init pass; waits on [#10409](https://github.com/gfx-rs/wgpu/issues/10409)), [#11055](https://github.com/gfx-rs/wgpu/issues/11055) (naga reflection), [#11070](https://github.com/gfx-rs/wgpu/issues/11070), [#11074](https://github.com/gfx-rs/wgpu/issues/11074) (integration branch of the naga stack), [#11089](https://github.com/gfx-rs/wgpu/issues/11089) (stacked on [#9053](https://github.com/gfx-rs/wgpu/issues/9053); CI red).

## Renovate PRs (9)

| PR | Update | CI | Action |
|---|---|---|---|
| [#11084](https://github.com/gfx-rs/wgpu/issues/11084), [#11085](https://github.com/gfx-rs/wgpu/issues/11085), [#11175](https://github.com/gfx-rs/wgpu/issues/11175) | Action patch versions | green | Merge. |
| [#11087](https://github.com/gfx-rs/wgpu/issues/11087) | `Cargo.lock` refresh (transitive `jiff` 1.0) | green | Merge. |
| [#11174](https://github.com/gfx-rs/wgpu/issues/11174) | CTS digest | green | Merge; `fail.lst` can need edits after a CTS run. |
| [#11176](https://github.com/gfx-rs/wgpu/issues/11176) | `libloading` 0.9 | red (18 failed) | Do not merge. wgpu-hal needs code changes. |
| [#11177](https://github.com/gfx-rs/wgpu/issues/11177), [#11178](https://github.com/gfx-rs/wgpu/issues/11178) | `windows-core` and `windows-result` 0.100 | red | Do not merge. They need one grouped update of all `windows` crates. |
| [#11179](https://github.com/gfx-rs/wgpu/issues/11179) | `bincode` 3 | red (56 failed) | Do not merge. 3.0.0 has no `serde` feature, which `wgpu-benchmark` uses. Close it or ignore the major version. |

## Issues assigned to you (3)

| Issue | Recommended action |
|---|---|
| [#10622](https://github.com/gfx-rs/wgpu/issues/10622) Encourage PR rationales | Ask kpreid to send the PR, and link CONTRIBUTING "designing new features". |
| [#9125](https://github.com/gfx-rs/wgpu/issues/9125) Actions job limits | GitHub raised the limit to 40 on 2026-09-17. Reply with the result, then keep the issue open for 60 plus cache storage, or close it as partly resolved. [#11109](https://github.com/gfx-rs/wgpu/issues/11109) changes the question. |
| [#8354](https://github.com/gfx-rs/wgpu/issues/8354) DXGI swapchain for Vulkan | [#8388](https://github.com/gfx-rs/wgpu/issues/8388) merged on 2026-11-25. Tick its box and state the rollout plan (default early in a release cycle). |

---

# Cross-cutting notes

## Decisions that only a maintainer can make

- **API and design:** [#10438](https://github.com/gfx-rs/wgpu/issues/10438) (async pipeline API; the only open item), [#10775](https://github.com/gfx-rs/wgpu/issues/10775) (`Extensions<T>` token or an unsafe `BackendAdapterOptionsMap::set`; teoxoy and andyleiserson differ), [#10880](https://github.com/gfx-rs/wgpu/issues/10880) (public `command_pool_trim_window` option), [#11078](https://github.com/gfx-rs/wgpu/issues/11078) (breaking change to the acceleration structure build API), [#11077](https://github.com/gfx-rs/wgpu/issues/11077) (indirect validation through a compute pass), [#11038](https://github.com/gfx-rs/wgpu/issues/11038) (surface buffer age and kept contents), [#11045](https://github.com/gfx-rs/wgpu/issues/11045) and [#11048](https://github.com/gfx-rs/wgpu/issues/11048) (breaking naga API changes in v31), [#11155](https://github.com/gfx-rs/wgpu/issues/11155) (`wgpu_int64` enable required at once or in phases), [#10597](https://github.com/gfx-rs/wgpu/issues/10597) (`Handle::from_usize` public; jimblandy objects in [#10088](https://github.com/gfx-rs/wgpu/issues/10088)), [#11063](https://github.com/gfx-rs/wgpu/issues/11063) (`CLIP_DISTANCES` moves to a different limit bucket), [#11181](https://github.com/gfx-rs/wgpu/issues/11181) (`EGL_BACK_BUFFER` on Wayland only or on all platforms), [#10288](https://github.com/gfx-rs/wgpu/issues/10288) (non-uniform acceleration structure indexing under the existing feature), [#10697](https://github.com/gfx-rs/wgpu/issues/10697) (non-standard builtin), [#10506](https://github.com/gfx-rs/wgpu/issues/10506) (Metal pass merging), [#11130](https://github.com/gfx-rs/wgpu/issues/11130) (a separate DX12 pool for transient allocations).
- **Release scope:** [#10985](https://github.com/gfx-rs/wgpu/issues/10985) (a v30.0.3), [#11077](https://github.com/gfx-rs/wgpu/issues/11077) and issue [#10659](https://github.com/gfx-rs/wgpu/issues/10659) (the v31 milestone).
- **Validation and safety:** [#11120](https://github.com/gfx-rs/wgpu/issues/11120) (ray query and acceleration structures in the WebGPU masks that content can express), [#11128](https://github.com/gfx-rs/wgpu/issues/11128) (a safe DMA-buf import), [#10890](https://github.com/gfx-rs/wgpu/issues/10890) (count draws from JS), [#11065](https://github.com/gfx-rs/wgpu/issues/11065) (a copy of the gpu-allocator memory-type order that an upgrade can break without a compile error).
- **Scope:** [#10778](https://github.com/gfx-rs/wgpu/issues/10778) (compile-time libwayland), [#10731](https://github.com/gfx-rs/wgpu/issues/10731) and [#10743](https://github.com/gfx-rs/wgpu/issues/10743) (OCLP workarounds), [#10725](https://github.com/gfx-rs/wgpu/issues/10725) (probing; the author asked on 2026-11-27 what the meeting of 2026-11-18 decided), [#10990](https://github.com/gfx-rs/wgpu/issues/10990) (inner-daemons asks to hold it for the shared zero-init pass).

## Highest-severity findings

- **[#11120](https://github.com/gfx-rs/wgpu/issues/11120) (high, from code, untrusted input):** no same-device check on the BLAS, TLAS, buffers and instances of an acceleration structure build. The gap is on trunk; the PR makes it reachable from content.
- **[#11120](https://github.com/gfx-rs/wgpu/issues/11120) (high, from code):** `ExperimentalFeatures::enabled()` runs behind `InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY`, which safe code can set.
- **[#11042](https://github.com/gfx-rs/wgpu/issues/11042) (high, from code, DoS):** one literal `0` for each padding byte; `@size` and `@align` allow padding up to `i32::MAX` bytes.
- **[#11128](https://github.com/gfx-rs/wgpu/issues/11128) (high):** safe API reads a buffer that a different process can write, and wgpu cannot check that the producer released it.
- **[#10890](https://github.com/gfx-rs/wgpu/issues/10890) (high, untrusted input):** count draws reach wgpu-core from Deno JS without argument validation on Vulkan and DX12.
- **[#10812](https://github.com/gfx-rs/wgpu/issues/10812) (high, safe-API UB):** child and parent textures share clear views, but every `Texture::drop` destroys them.
- **[#10506](https://github.com/gfx-rs/wgpu/issues/10506) (high, UB; your queue):** ICB setup for multi-draws is encoded after the pass that uses it when indirect validation is off.
- **[#9940](https://github.com/gfx-rs/wgpu/issues/9940) (high, DoS):** the SPIR-V constant writer is exponential in nesting depth. Found by jimblandy. The draft [#11037](https://github.com/gfx-rs/wgpu/issues/11037) is the alternative.
- **[#11132](https://github.com/gfx-rs/wgpu/issues/11132) (medium, from code, DoS):** `contains_bool` has no memo, so a struct graph with shared members takes exponential time. The verdict is "Close" in favor of [#11034](https://github.com/gfx-rs/wgpu/issues/11034).
- **[#11124](https://github.com/gfx-rs/wgpu/issues/11124) (medium, from code):** it accepts `f16` conversions of values in (65504, 65520), which the WGSL specification makes an error.
- **[#10796](https://github.com/gfx-rs/wgpu/issues/10796) (medium, from code):** only `stride * index` is checked for overflow; the sum of the offsets can still wrap to an address that is in bounds.
- **[#11040](https://github.com/gfx-rs/wgpu/issues/11040) (medium, from code):** the duplicate function stays for storage formats that map to one HLSL type, such as `rgba8uint` and `rgba32uint`.
- **[#11038](https://github.com/gfx-rs/wgpu/issues/11038) (medium):** Vulkan uses `clipped(true)`, so a kept image can report an age above 0 with undefined pixels.
- **[#11049](https://github.com/gfx-rs/wgpu/issues/11049) (medium):** `max_buffers_and_acceleration_structures_per_shader_stage` stays at the requested value, so a layout that obeys every reported limit can fail. Raised by teoxoy.
- **[#11122](https://github.com/gfx-rs/wgpu/issues/11122) (medium, from code):** wgpu-hal turns on `VK_KHR_portability_subset` on Apple only; a portability driver on Linux or Windows gets a device without it.
- **[#10901](https://github.com/gfx-rs/wgpu/issues/10901) (medium, from code):** the new stride check rejects a plain literal stride.
- **[#10981](https://github.com/gfx-rs/wgpu/issues/10981) (medium, from code):** 10-bit EGL configs can sort first on every EGL platform.
- **[#10838](https://github.com/gfx-rs/wgpu/issues/10838) (medium):** the empty BLAS reads the zero buffer without BLAS-input usage or a barrier.
- **[#10875](https://github.com/gfx-rs/wgpu/issues/10875) (medium):** every Metal command buffer error loses the device, including the iOS background error.
- **[#10676](https://github.com/gfx-rs/wgpu/issues/10676) (medium):** valid WGSL with an override can fail pipeline creation.
- **Trunk, not in a PR:** `naga/src/back/hlsl/conv.rs:145` maps `Rg32Uint` to `int4` and `Rg32Sint` to `uint4`; the signs look swapped (found during the review of [#11040](https://github.com/gfx-rs/wgpu/issues/11040), from code). `add_object` in the DX12 pipeline stream code reads struct padding bytes as `u8` (found during the review of [#11071](https://github.com/gfx-rs/wgpu/issues/11071), from code).

## Policy: agent-written PRs

AGENTS.md does not allow fully agentic PRs. Give one answer for all of these:

- **Both agent boxes checked (code and description):** [#10981](https://github.com/gfx-rs/wgpu/issues/10981), [#10750](https://github.com/gfx-rs/wgpu/issues/10750), [#10831](https://github.com/gfx-rs/wgpu/issues/10831) (agent account), [#10862](https://github.com/gfx-rs/wgpu/issues/10862), [#11000](https://github.com/gfx-rs/wgpu/issues/11000), [#11071](https://github.com/gfx-rs/wgpu/issues/11071) (self-review unchecked), [#11155](https://github.com/gfx-rs/wgpu/issues/11155), [#11157](https://github.com/gfx-rs/wgpu/issues/11157), [#10597](https://github.com/gfx-rs/wgpu/issues/10597), [#10796](https://github.com/gfx-rs/wgpu/issues/10796), and the acoliver stack [#10287](https://github.com/gfx-rs/wgpu/issues/10287), [#10288](https://github.com/gfx-rs/wgpu/issues/10288), [#10289](https://github.com/gfx-rs/wgpu/issues/10289), [#10292](https://github.com/gfx-rs/wgpu/issues/10292) (he says he reviewed it).
- **"Created by an Agent" checked:** [#11131](https://github.com/gfx-rs/wgpu/issues/11131), [#11132](https://github.com/gfx-rs/wgpu/issues/11132), [#11133](https://github.com/gfx-rs/wgpu/issues/11133), [#11135](https://github.com/gfx-rs/wgpu/issues/11135) and [#11134](https://github.com/gfx-rs/wgpu/issues/11134) (matthargett; the description box is unchecked but the "LLM Use?" text says an agent drafted it), [#10979](https://github.com/gfx-rs/wgpu/issues/10979), [#10990](https://github.com/gfx-rs/wgpu/issues/10990), [#10991](https://github.com/gfx-rs/wgpu/issues/10991) (matthargett), [#11063](https://github.com/gfx-rs/wgpu/issues/11063) and [#11064](https://github.com/gfx-rs/wgpu/issues/11064) ("Entirely LLM generated"), [#11077](https://github.com/gfx-rs/wgpu/issues/11077) (the author says he only skimmed the tests), [#11119](https://github.com/gfx-rs/wgpu/issues/11119).
- **Self-review box unchecked:** [#11124](https://github.com/gfx-rs/wgpu/issues/11124), [#11140](https://github.com/gfx-rs/wgpu/issues/11140), [#11128](https://github.com/gfx-rs/wgpu/issues/11128), [#11075](https://github.com/gfx-rs/wgpu/issues/11075), [#11073](https://github.com/gfx-rs/wgpu/issues/11073), [#11129](https://github.com/gfx-rs/wgpu/issues/11129), [#11130](https://github.com/gfx-rs/wgpu/issues/11130), [#11152](https://github.com/gfx-rs/wgpu/issues/11152), [#11153](https://github.com/gfx-rs/wgpu/issues/11153), and your own [#10983](https://github.com/gfx-rs/wgpu/issues/10983).
- **No disclosure section:** [#11091](https://github.com/gfx-rs/wgpu/issues/11091), [#11117](https://github.com/gfx-rs/wgpu/issues/11117), [#11104](https://github.com/gfx-rs/wgpu/issues/11104), [#11069](https://github.com/gfx-rs/wgpu/issues/11069), [#11038](https://github.com/gfx-rs/wgpu/issues/11038), [#11103](https://github.com/gfx-rs/wgpu/issues/11103), [#11122](https://github.com/gfx-rs/wgpu/issues/11122), the lint series ([#11076](https://github.com/gfx-rs/wgpu/issues/11076), [#11107](https://github.com/gfx-rs/wgpu/issues/11107), [#11141](https://github.com/gfx-rs/wgpu/issues/11141), [#11166](https://github.com/gfx-rs/wgpu/issues/11166), [#11182](https://github.com/gfx-rs/wgpu/issues/11182)), and the draft [#11173](https://github.com/gfx-rs/wgpu/issues/11173).
- **Claude Code wrote the description at the author's direction:** [#10985](https://github.com/gfx-rs/wgpu/issues/10985).
- **Mostly LLM-written with an open policy question:** [#10676](https://github.com/gfx-rs/wgpu/issues/10676), [#10725](https://github.com/gfx-rs/wgpu/issues/10725), [#10880](https://github.com/gfx-rs/wgpu/issues/10880).
- The body of [#11155](https://github.com/gfx-rs/wgpu/issues/11155) still holds a hidden HTML comment from an agent to the author ("DRAFT for you to rewrite. Not posted anywhere."). A comment on [#11091](https://github.com/gfx-rs/wgpu/issues/11091) ends with a hidden marker, which is a sign of text that a tool posted.

## Dependencies and landing order

- **naga call order:** [#11081](https://github.com/gfx-rs/wgpu/issues/11081) (validator) and [#11088](https://github.com/gfx-rs/wgpu/issues/11088) (glsl-in) fix one root problem at two layers and can land in any order. [#11081](https://github.com/gfx-rs/wgpu/issues/11081) alone removes the panic.
- **naga const-eval casts:** [#11047](https://github.com/gfx-rs/wgpu/issues/11047) and [#11124](https://github.com/gfx-rs/wgpu/issues/11124) touch one match and merge cleanly in code.
- **naga WGSL extensions:** [#11048](https://github.com/gfx-rs/wgpu/issues/11048) before [#11155](https://github.com/gfx-rs/wgpu/issues/11155) (they conflict in five files; after [#11048](https://github.com/gfx-rs/wgpu/issues/11048), [#11155](https://github.com/gfx-rs/wgpu/issues/11155) is small). [#11108](https://github.com/gfx-rs/wgpu/issues/11108) before [#11140](https://github.com/gfx-rs/wgpu/issues/11140): both use `WgslLanguageFeatures` bit `1 << 5`, and git does not show the clash.
- **naga SPIR-V layout decorations:** [#11034](https://github.com/gfx-rs/wgpu/issues/11034), [#11132](https://github.com/gfx-rs/wgpu/issues/11132), [#9295](https://github.com/gfx-rs/wgpu/issues/9295) and the draft [#11173](https://github.com/gfx-rs/wgpu/issues/11173) change the same functions. Land [#11034](https://github.com/gfx-rs/wgpu/issues/11034) (ask it to cover the three payload address spaces), close [#11132](https://github.com/gfx-rs/wgpu/issues/11132), and fix the shared buffer-and-local case later.
- **naga MSL constants:** [#11042](https://github.com/gfx-rs/wgpu/issues/11042) and [#11043](https://github.com/gfx-rs/wgpu/issues/11043) do not overlap in code; both are part of [#4348](https://github.com/gfx-rs/wgpu/issues/4348).
- **naga ray query:** [#10694](https://github.com/gfx-rs/wgpu/issues/10694) and [#10600](https://github.com/gfx-rs/wgpu/issues/10600) in any order, then [#10697](https://github.com/gfx-rs/wgpu/issues/10697) (adapt to the [#10600](https://github.com/gfx-rs/wgpu/issues/10600) helper signature). Land [#11171](https://github.com/gfx-rs/wgpu/issues/11171) (the HLSL fix), then [#11170](https://github.com/gfx-rs/wgpu/issues/11170) (its test).
- **naga snapshots:** [#10600](https://github.com/gfx-rs/wgpu/issues/10600) and [#10957](https://github.com/gfx-rs/wgpu/issues/10957) conflict in `naga/tests/out/spv/wgsl-operators.spvasm`; the PR that lands second regenerates it.
- **naga pass stack (drafts):** [#11045](https://github.com/gfx-rs/wgpu/issues/11045) (ready), then [#11079](https://github.com/gfx-rs/wgpu/issues/11079), then [#10409](https://github.com/gfx-rs/wgpu/issues/10409). [#10355](https://github.com/gfx-rs/wgpu/issues/10355), [#11046](https://github.com/gfx-rs/wgpu/issues/11046) and [#11070](https://github.com/gfx-rs/wgpu/issues/11070) are built on [#10409](https://github.com/gfx-rs/wgpu/issues/10409). [#11058](https://github.com/gfx-rs/wgpu/issues/11058) is in [#11046](https://github.com/gfx-rs/wgpu/issues/11046). [#11074](https://github.com/gfx-rs/wgpu/issues/11074) holds all of them. [#11055](https://github.com/gfx-rs/wgpu/issues/11055) is in [#9843](https://github.com/gfx-rs/wgpu/issues/9843).
- **naga vector flattening:** the draft [#11037](https://github.com/gfx-rs/wgpu/issues/11037) is the alternative to [#9940](https://github.com/gfx-rs/wgpu/issues/9940).
- **naga cooperative matrix:** [#10901](https://github.com/gfx-rs/wgpu/issues/10901) first. Then [#10596](https://github.com/gfx-rs/wgpu/issues/10596) rebases its capability arm, and [#10414](https://github.com/gfx-rs/wgpu/issues/10414) resolves a conflict in `naga/src/valid/expression.rs`.
- **Clip distances:** [#11063](https://github.com/gfx-rs/wgpu/issues/11063) (DX12), [#11064](https://github.com/gfx-rs/wgpu/issues/11064) (WebGL2) and [#10811](https://github.com/gfx-rs/wgpu/issues/10811) (MSL mesh shaders) merge with each other. [#10811](https://github.com/gfx-rs/wgpu/issues/10811) and [#11063](https://github.com/gfx-rs/wgpu/issues/11063) add almost the same test input.
- **Workgroup zero-init:** [#10800](https://github.com/gfx-rs/wgpu/issues/10800) must land after the draft [#11046](https://github.com/gfx-rs/wgpu/issues/11046); without it, matthargett measured a 2.4 to 6.2 times GPU-time slowdown on A12. [#11046](https://github.com/gfx-rs/wgpu/issues/11046) competes with [#10990](https://github.com/gfx-rs/wgpu/issues/10990). [#10800](https://github.com/gfx-rs/wgpu/issues/10800) supersedes [#10673](https://github.com/gfx-rs/wgpu/issues/10673) (draft).
- **Device loss:** [#11169](https://github.com/gfx-rs/wgpu/issues/11169) (wgpu-core) first. [#10875](https://github.com/gfx-rs/wgpu/issues/10875) contains it and shrinks to the Metal part. [#11134](https://github.com/gfx-rs/wgpu/issues/11134) (deno) depends on it for the behavior that sagudev asked for; its `destroy()` commit can land alone. [#11135](https://github.com/gfx-rs/wgpu/issues/11135) and [#11134](https://github.com/gfx-rs/wgpu/issues/11134) conflict only in `CHANGELOG.md`.
- **Vulkan workaround bits:** [#11133](https://github.com/gfx-rs/wgpu/issues/11133) uses `1 << 5`; [#10991](https://github.com/gfx-rs/wgpu/issues/10991) uses `1 << 5` and `1 << 6`. Git does not show the clash; the second to land must use different bits.
- **Vulkan command encoder:** [#10880](https://github.com/gfx-rs/wgpu/issues/10880) and [#11030](https://github.com/gfx-rs/wgpu/issues/11030) both edit `CommandEncoder::reset_all`; the second needs a small rebase.
- **Vulkan DMA-buf:** [#11128](https://github.com/gfx-rs/wgpu/issues/11128) and [#10629](https://github.com/gfx-rs/wgpu/issues/10629) rewrite `texture_from_dmabuf_fd` with different signatures.
- **DX12 allocation:** [#11069](https://github.com/gfx-rs/wgpu/issues/11069) first (it does not conflict). [#11152](https://github.com/gfx-rs/wgpu/issues/11152) and [#11130](https://github.com/gfx-rs/wgpu/issues/11130) both rewrite `create_placed_*` in `dx12/suballocation.rs`; the second needs a rebase.
- **EGL:** [#11167](https://github.com/gfx-rs/wgpu/issues/11167) is the second commit of [#11062](https://github.com/gfx-rs/wgpu/issues/11062); close [#11167](https://github.com/gfx-rs/wgpu/issues/11167). NVIDIA on Wayland needs [#11062](https://github.com/gfx-rs/wgpu/issues/11062) and [#11181](https://github.com/gfx-rs/wgpu/issues/11181) together. [#10981](https://github.com/gfx-rs/wgpu/issues/10981) does not conflict with them in code.
- **Multiview:** your draft [#11051](https://github.com/gfx-rs/wgpu/issues/11051) and the draft [#10804](https://github.com/gfx-rs/wgpu/issues/10804) fix the same per-layer initialization problem.
- **Ray tracing:** land [#11168](https://github.com/gfx-rs/wgpu/issues/11168), then [#10287](https://github.com/gfx-rs/wgpu/issues/10287) rebases and drops its copy of the duplicate any-hit fix (keep its test). [#10292](https://github.com/gfx-rs/wgpu/issues/10292) carries the [#9645](https://github.com/gfx-rs/wgpu/issues/9645) commit; land [#10292](https://github.com/gfx-rs/wgpu/issues/10292) and close [#9645](https://github.com/gfx-rs/wgpu/issues/9645). [#10289](https://github.com/gfx-rs/wgpu/issues/10289) contains [#10288](https://github.com/gfx-rs/wgpu/issues/10288); land [#10288](https://github.com/gfx-rs/wgpu/issues/10288) first. [#11078](https://github.com/gfx-rs/wgpu/issues/11078) and [#11080](https://github.com/gfx-rs/wgpu/issues/11080) conflict in `wgpu-core/src/ray_tracing.rs`, and the [#11080](https://github.com/gfx-rs/wgpu/issues/11080) test uses the build API that [#11078](https://github.com/gfx-rs/wgpu/issues/11078) changes. [#11120](https://github.com/gfx-rs/wgpu/issues/11120) does not build after [#11078](https://github.com/gfx-rs/wgpu/issues/11078) or [#11080](https://github.com/gfx-rs/wgpu/issues/11080) without changes.
- **Metal multi-draw:** land [#9679](https://github.com/gfx-rs/wgpu/issues/9679) before [#10890](https://github.com/gfx-rs/wgpu/issues/10890), then drop the duplicate alignment change from [#10890](https://github.com/gfx-rs/wgpu/issues/10890). The [#10506](https://github.com/gfx-rs/wgpu/issues/10506) ordering bug also affects [#9679](https://github.com/gfx-rs/wgpu/issues/9679).
- **Metal MSL / Intel:** [#10725](https://github.com/gfx-rs/wgpu/issues/10725), then [#10731](https://github.com/gfx-rs/wgpu/issues/10731), then [#10743](https://github.com/gfx-rs/wgpu/issues/10743).
- **Lint series:** the five PRs do not conflict. After [#11141](https://github.com/gfx-rs/wgpu/issues/11141) and [#11166](https://github.com/gfx-rs/wgpu/issues/11166) both land, one `#[allow]` and one `#![warn]` are redundant.
- **Changelog:** [#10983](https://github.com/gfx-rs/wgpu/issues/10983), then the v31 release, then [#10984](https://github.com/gfx-rs/wgpu/issues/10984). Many of the ready PRs conflict with trunk in `CHANGELOG.md` only.
- **Renovate:** [#11177](https://github.com/gfx-rs/wgpu/issues/11177) and [#11178](https://github.com/gfx-rs/wgpu/issues/11178) must land together with the other `windows` crates.

## Infrastructure problems seen in CI

- The v30 MSRV Minimal Versions job fails: `cargo` cannot fetch the `libtest-mimic` fork rev `9979b3c`, which no branch holds. It blocks [#10985](https://github.com/gfx-rs/wgpu/issues/10985).
- [#11117](https://github.com/gfx-rs/wgpu/issues/11117): Windows attempt 1 was cancelled and the retry was skipped; rerun the job.
- Cancelled macOS jobs are on the head of [#10506](https://github.com/gfx-rs/wgpu/issues/10506), and on the drafts [#10790](https://github.com/gfx-rs/wgpu/issues/10790), [#9353](https://github.com/gfx-rs/wgpu/issues/9353) and [#9975](https://github.com/gfx-rs/wgpu/issues/9975).
- Metal `poll::wait_on_submission_with_timeout` times out on the paravirtual Mac runner. PRs whose base is older than [#11015](https://github.com/gfx-rs/wgpu/issues/11015) can fail on it: [#10984](https://github.com/gfx-rs/wgpu/issues/10984), [#10292](https://github.com/gfx-rs/wgpu/issues/10292).
- `cts_runner` can exit with status 0 and no results for `uncapturederror:iff_uncaptured`, and `cargo xtask cts` counts that as a pass (found during the review of [#11134](https://github.com/gfx-rs/wgpu/issues/11134), from code).

## Limits of this pass

- No builds or tests were run. High and medium findings that say "from code" were not reproduced.
- A member comment that reviews nothing and asks nothing is not review contact. One such comment is left out by hand ([#11081](https://github.com/gfx-rs/wgpu/issues/11081), 2026-11-29); others can be in the counts.
- The entries that were not written again in this update have **Reviewed** dates before 2026-11-30. Their **State** and **Waiting** lines are current; their findings were not checked again.
- Large diffs had a targeted review; the **Depth** line of the entry says what was skipped ([#11140](https://github.com/gfx-rs/wgpu/issues/11140), [#11078](https://github.com/gfx-rs/wgpu/issues/11078), [#8653](https://github.com/gfx-rs/wgpu/issues/8653) and others).
- [#11038](https://github.com/gfx-rs/wgpu/issues/11038): the Vulkan `clipped` behavior was not checked against the specification text.
- [#11168](https://github.com/gfx-rs/wgpu/issues/11168): the doc sentence about ray queries was not checked against the specifications.
- [#11048](https://github.com/gfx-rs/wgpu/issues/11048): it removes public naga types that Firefox can use ([#8237](https://github.com/gfx-rs/wgpu/issues/8237)); Firefox was not checked.
- [#11071](https://github.com/gfx-rs/wgpu/issues/11071): it is not known if D3D12 reads the wrong pointer on 32-bit Windows before it rejects the stream.
- [#10804](https://github.com/gfx-rs/wgpu/issues/10804): the cause of the red Test Linux job was not traced.
- The three issue entries were not read again in this update.
- [#10875](https://github.com/gfx-rs/wgpu/issues/10875) iOS background behavior and [#10860](https://github.com/gfx-rs/wgpu/issues/10860) watchOS indirect dispatch were not checked on hardware.

---

# Details

Entries are grouped by area and sorted by number. **Reviewed** is the date of the last code review of the entry. **State** and **Waiting** are computed again at each update; the day count in **Waiting** is as of the date of the update.

## naga

#### [#9295](https://github.com/gfx-rs/wgpu/issues/9295): fix(naga/spv): emit layoutless types for Workgroup storage class variables ([@kvark](https://github.com/kvark))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-13.
- **Waiting:** 18 days, since 2026-11-12 (no author action after the last review contact). Last review contact: 2026-11-12, inner-daemons, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance normal; Two confirmed bugs and no answer from the author; the validation error it fixes has limited reach.
- **Waiting on:** kvark and maintainer. kvark must say if he will continue, and if he will adopt [#10928](https://github.com/gfx-rs/wgpu/issues/10928). inner-daemons said that he will look at the PR again.
- **Last activity:** 2026-11-13, 5andr0, comment. 0 days.
- **Approvals:** none (cwfitzgerald CHANGES_REQUESTED, asking for regenerated GLSL sidecars)
- **CI:** green (old run, 2026-09-21); has conflicts
- **Summary:** The SPIR-V backend stops adding `ArrayStride`/`Offset`/`MatrixStride`/`ColMajor` to types that only Workgroup or TaskPayload variables use (VUID-StandaloneSpirv-None-10684). Types that buffer variables also use get an undecorated copy on SPIR-V 1.4+. Loads and stores convert between the two types with `OpCopyLogical`.
- **Findings:**
  1. [high, reasoned from code] Arena `ptr<workgroup, S>` types point to the decorated `S`, because `write_workgroup_types` runs after the arena loop. A call `f(&wg)` with a shared `S` gives an argument/parameter type mismatch.
  2. [medium, reasoned from code] The mesh output wrapper (`mesh_shader.rs:91,114,127,546,686-708`) uses default type IDs for Workgroup pointers. This is wrong when the output array type is shared with a buffer.
  3. [medium] No test covers the copy path: the test toml sets no SPIR-V version, and no type is shared.
- **To land:** Either rebase and fix bugs 1 and 2 and add the shared-type 1.4 test here, or replace this PR with [#10928](https://github.com/gfx-rs/wgpu/issues/10928)'s commit, which already has kvark as co-author.
- **Move-along action:** ask kvark to take [#10928](https://github.com/gfx-rs/wgpu/issues/10928)'s commit into [#9295](https://github.com/gfx-rs/wgpu/issues/9295) and then fix the mesh wrapper and add a `ptr<workgroup, S>` test. Close [#10928](https://github.com/gfx-rs/wgpu/issues/10928) after that. If kvark does not answer, inner-daemons can adopt [#10928](https://github.com/gfx-rs/wgpu/issues/10928).
- **Depth:** status only for [#9295](https://github.com/gfx-rs/wgpu/issues/9295)'s code (unchanged). Full comparison with [#10928](https://github.com/gfx-rs/wgpu/issues/10928).

#### [#9940](https://github.com/gfx-rs/wgpu/issues/9940): fix(naga): Additional cases of vector flattening ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-10-21.
- **Waiting:** 40 days, since 2026-10-21 (no author action after the last review contact). Last review contact: 2026-10-21, jimblandy, review commented.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance high; It fixes wrong constant results and a const-eval panic on untrusted WGSL, but it adds an exponential SPIR-V constant writer.
- **Waiting on:** author (andyleiserson). jimblandy requested changes on 2026-10-21.
- **Last activity:** 2026-10-21, jimblandy, CHANGES_REQUESTED review plus a follow-up comment with a 13 s repro. 16 days ago.
- **Approvals:** none
- **CI:** green (head 907bb9c, rebased by jimblandy on 2026-10-21)
- **Summary:** Flattens nested vector composes before SPIR-V `OpConstantComposite`, and before const-eval swizzle/index/select. This fixes wrong constant results ([#10463](https://github.com/gfx-rs/wgpu/issues/10463)) and a const `select` panic. It also refactors `flatten_compose` to emit `FlattenedComponent::Zero`, and dedups the SPIR-V constant writer.
- **Findings:**
  1. [high] `naga/src/back/spv/writer.rs:109` (open jimblandy thread) recursively calls `write_constant_expr` on operands. This is exponential in the nesting depth: a 28-deep `array<...,2>()` takes 13 s in release. That is a DoS on untrusted WGSL (Firefox).
  2. [high] `naga/src/proc/constant_evaluator.rs:2313` (open jimblandy thread) is a regression. `eval_constructors` no longer lowers matrix columns, so `const m = mat2x2f(vec2f(), vec2f(1.0)); const v = vec2f(1.0,2.0) * m;` now panics.
  3. [medium] There is no CHANGELOG entry, although the description checklist says it is "_Needed_". This is a user-visible correctness fix.
  4. [low] Commit hygiene (jimblandy): the commit "Extend eval_zero_value_and_splat to composes" does not pass tests alone. The PR is marked Rebase, so squash it with the next commit or switch the PR to squash.
  5. [low] Design question, not blocking: jimblandy suggested removing flattening from the IR, and later agreed to go ahead with this approach.
- **To land:** fix the exponential recursion (use cached `constant_ids`). Fix the matrix-column panic and add a snapshot or test for it. Add a CHANGELOG entry. Fix or squash the commit that does not build alone.
- **Move-along action:** ping author (andyleiserson) on jimblandy's two 2026-10-21 threads.
- **Depth:** targeted (timeline and threads in full, diff file list. I relied on jimblandy's review for the code and did not re-review the 27 files.)

**CI and status check ([#9940](https://github.com/gfx-rs/wgpu/issues/9940): fix(naga): Additional cases of vector flattening):**

> - **Open questions from the first pass:** full CI on current head (first pass saw 30 of about 67).
> - **Answers:**
>   1. [confirmed] All 69 check runs complete with no failure: 65 success, 2 neutral (Mergify Merge Queue, Mergify Merge Protections), 2 skipped ("Trigger head-approved check"). Head 907bb9c. `mergeable_state: blocked`, `mergeable: true`.
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none

#### [#10288](https://github.com/gfx-rs/wgpu/issues/10288): [naga] fix validator panic on non-constant indexing of acceleration structure binding arrays ([@acoliver](https://github.com/acoliver))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; The code fix is 6 lines plus one Vulkan capability line, and it removes a naga validator panic that a shader can cause when the embedder enables `ACCELERATION_STRUCTURE_BINDING_ARRAY`.
- **Waiting on:** maintainer (first review; no maintainer reply since it opened on 2026-09-08). No reviewer is requested.
- **Last activity:** 2026-11-22, matthargett, comment on [#10289](https://github.com/gfx-rs/wgpu/issues/10289): the stack, which includes this commit, passes `binding_array` and `naga_capabilities` tests on an A18 Pro and an A14. The last push to this PR was 2026-11-20.
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** green (66 success, 2 neutral, 1 skipped).
- **Summary:** One commit (`8a2ce457`) on trunk, independent of the other Metal PRs. In the analyzer, `Access` on a `binding_array<acceleration_structure>` falls through to the buffer arm and hits `unreachable!()` (`naga/src/valid/analyzer.rs:590` on trunk), because the global is in the `Handle` address space. The PR maps acceleration structures to `ACCELERATION_STRUCTURE_BINDING_ARRAY`, which makes non-uniform indexing legal under that capability, and adds `ShaderNonUniform` to the Vulkan SPIR-V capabilities when the feature is on. Adds a `wgsl_errors` test that panics without the fix and a SPIR-V and HLSL snapshot. Agent disclosure: both boxes are checked ("automatically created by an Agent" and "description automatically written by an Agent"). The LLM section says that agents wrote the code and tests under the author's direction and that the author reviewed them.
- **Findings:**
  1. [medium] Reach of the panic. The analyzer computes the needed capability before it checks uniformity, so every non-constant index panics, uniform or not. `validate_global_var` (`naga/src/valid/interface.rs:997`) rejects the global first if the validator does not have `ACCELERATION_STRUCTURE_BINDING_ARRAY`, and `Validator::validate` stops at the first global error (`naga/src/valid/mod.rs:876`). So the panic needs that capability. wgpu enables it only with the native-only feature `ACCELERATION_STRUCTURE_BINDING_ARRAY` (`wgpu-naga-bridge/src/lib.rs:68`) on Vulkan and DX12. WebGPU content in Firefox cannot reach it; a native application that compiles shaders from users with that feature can, and so can the naga CLI. From code.
  2. [medium] The fix is complete for this panic. The other `unreachable!()` arms in the same match stay unreachable: `naga/src/valid/type.rs:977-990` allows only structs (in `Uniform` or `Storage` space, so the buffer arm matches) and non-`DATA` handle types as binding array elements, and images and samplers have their own arms. The new arm cannot add a validation error, because the global already needs the same capability. From code.
  3. [medium] Policy, not code: both agent-disclosure boxes are checked. The repository does not allow fully agentic PRs, and the template asks for a hand-written description. The maintainer must decide if the author's statement ("under my direction", "I reviewed the results") is sufficient.
  4. [low] Design decision: non-uniform indexing of acceleration structure arrays has no separate feature, unlike textures, samplers and buffers. The Vulkan "Descriptor Set Interface" list says acceleration structures are "Always supported" for non-uniform indexing. The HLSL snapshot emits `NonUniformResourceIndex`; the SPIR-V snapshot emits `ShaderNonUniform` and `NonUniform` decorations. I did not check the D3D12 rule. The maintainer should accept this choice explicitly, because it changes the documented meaning of a public feature (`wgpu-types/src/features.rs:1132`).
  5. [low] How small the PR can be. The necessary part is the 6-line arm in `naga/src/valid/analyzer.rs`, the `wgsl_errors` test (35 lines) and the CHANGELOG line. The Vulkan line in `wgpu-hal/src/vulkan/adapter.rs:2813-2823` is also necessary with this design: without `ShaderNonUniform`, the SPIR-V writer returns a `MissingCapabilities` error for `NonUniform` (`naga/src/back/spv/writer.rs:4093`), so a non-uniform index that passes validation fails at pipeline creation. The snapshot test (`ray-query-binding-arrays.wgsl` and `.toml`, 76 lines) and its generated HLSL and SPIR-V output (about 760 lines) are optional; they are the only check that the backends emit the non-uniform markers. The minimal form is about 50 hand-written lines. An even smaller fix that rejects non-uniform indexing with an error would need a new error or capability; it is not simpler.
  6. [low] No GPU test in this PR. The Vulkan GPU test for non-uniform indexing (`binding_array_tlas_non_uniform_index`) is in [#10289](https://github.com/gfx-rs/wgpu/issues/10289).
- **To land:** maintainer review; a decision on finding 3 and finding 4. Optional: drop the snapshot test to make the diff small. It can land before the release.
- **Move-along action:** review the 6-line analyzer change and the Vulkan capability line; decide on the agent-disclosure policy for the acoliver PRs.
- **Depth:** full (snapshot output files read only for the non-uniform markers). No new commits since the review of 2026-11-20; old findings checked against the same head.

#### [#10414](https://github.com/gfx-rs/wgpu/issues/10414): feat(naga): support non-square cooperative matrix tiles ([@kvark](https://github.com/kvark))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-10-28.
- **Waiting:** 66 days, since 2026-09-25 (author pushed after the last review contact). Last review contact: 2026-09-24, inner-daemons, review changes_requested.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs a rebase and a validation fix; cooperative matrices have a small audience.
- **Waiting on:** author (merge conflict). After the rebase, it waits on inner-daemons, whose 3 threads have answers but are not resolved. infosave2007 published a rebased branch and reported that the GPU test passes on an RTX 5090.
- **CI:** green (from 2026-09-25, before the conflict. The mergeable state is `dirty`.)
- **Summary:** Adds `coop_mat8x16`/`coop_mat16x8` (columns first, like `matCxR`). `coopMultiplyAdd` now checks the K×M / N×K / N×M shapes and requires that A and B have the same scalar type. wgpu-core gives naga the set of tile shapes that the adapter reports, and naga rejects types with other shapes. The PR also updates the documentation to use the columns-by-rows convention and adds a GPU example test.
- **Findings:**
  1. [medium] `wgpu-core/src/device/resource.rs:374-397`, `naga/src/valid/type.rs:461` The shape check takes the union of all A/B/C shapes from all configurations and ignores scalar type and role. A shader can mix shapes from different configurations and still pass. Example: (8,8,8,f32) and (M=8,N=16,K=16,f16) together allow the shapes A=8x8, B=16x8, C=16x8, which form an M=8,N=16,K=8 multiply that no configuration supports. On Vulkan this violates the `OpTypeCooperativeMatrixKHR`/MulAdd VUIDs. The feature is `EXPERIMENTAL_*`, so this is not a safe-API UB hole. But the docs bullet "Tile sizes (M, N, K) and scalar types match at least one entry" (cooperative_matrices.rs ~413) claims more than the code validates. Either validate full (M,N,K,ab,cr) configurations at `CooperativeMultiplyAdd`, or reword the docs.
  2. [low] `naga/src/valid/mod.rs:680` `Validator::new` with `COOPERATIVE_MATRIX` allows all 4 shapes. The MSL backend then emits `simdgroup_half16x8`, which Metal does not have, so standalone naga users (the CLI) get MSL that does not compile instead of a naga error. wgpu is protected because Metal reports only 8x8.
  3. [low] `wgpu-core/src/device/resource.rs:2619` `adapter.cooperative_matrix_properties()` and the shape list are computed again for every shader module creation, also when the feature is off. This is cheap, but it could be computed once per device.
  4. [low] The PR is 971 lines. 338 of them are the GPU test that inner-daemons requested. The documentation rewrite (columns-first, `u32`/`CooperativeScalarType` field types) is partly unrelated scope.
- **To land:** Rebase (the conflict is only in `naga/tests/naga/validation.rs`, and infosave2007's branch already resolves it). Fix the docs/validation mismatch in finding 1. Ask inner-daemons to resolve the threads.
- **Depth:** full for the naga, wgpu-core and docs changes. I did not read the GPU test (`examples/features/src/cooperative_matrix/tests.rs`) or the `wgsl_errors`/`validation.rs` test bodies. I checked that the SPIR-V snapshot emits Rows/Columns in the right order and with the right load strides.

Targeted pass on: naga validation of untrusted shaders, feature/capability gating, and test coverage. Backend codegen correctness got only a light read.

#### [#10596](https://github.com/gfx-rs/wgpu/issues/10596): Support BF16 type storage and cooperative matrix operations ([@kvark](https://github.com/kvark))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-13.
- **Waiting:** 17 days, since 2026-11-13 (no author action after the last review contact). Last review contact: 2026-11-13, inner-daemons, review changes_requested.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance low; A design question from the reviewer has no answer; it has conflicts.
- **Waiting on:** author (kvark). inner-daemons requested changes on 11-13 and asks whether the planned `subgroup_matrix` extension replaces cooperative matrices.
- **CI:** green on head `ed22a76` (all 66 non-Mergify checks pass). The PR is `dirty` (it has merge conflicts with trunk), so it needs a rebase.
- **Summary:** Adds `ScalarKind::BFloat` and `Literal::BF16` to naga IR, a `wgpu_bfloat16` WGSL enable extension, and `Capabilities::SHADER_BFLOAT16`. bf16 is allowed only for storage, `f32 <-> bf16` conversions, and cooperative-matrix operands. The SPIR-V (`SPV_KHR_bfloat16`) and MSL 3.1+ (`bfloat`) backends support it. GLSL and HLSL reject it.
- **Findings:**
  1. [medium] `naga/src/proc/constant_evaluator.rs:2882` (`binary_op`): the const evaluator folds `==`, `!=`, `<`, `<=`, `>`, `>=` on two `Literal::BF16` values into a `bool` literal, using the generic `Literal` comparison. The new runtime validator rule (`valid/expression.rs`, Equal/NotEqual/Less... reject `BFloat`) never sees these expressions, so `const b = bf16(1.0) < bf16(2.0);` is accepted even though the same comparison is rejected at runtime. Add `BF16` rejection to the const-eval comparison path, and add an error test for it.
  2. [medium] `naga/tests/naga/bf16.rs` (new, about 280 lines): all coverage is in a custom test module that checks the output with `assembly.contains(...)`. Nothing is added under `naga/tests/in/wgsl` with snapshots, so CI's `Validate: SPIR-V` (spirv-val) and `Validate: MSL` jobs never check the generated bf16 SPIR-V or MSL. Add a snapshot input (SPIR-V and MSL targets) so the output is validated. Also add the enable-extension test to `wgsl_errors.rs`, which is the convention for enable extensions.
  3. [low] `naga/src/back/spv/writer.rs:1993`: each bf16 type declaration inserts `StorageBuffer16BitAccess`, `UniformAndStorageBuffer16BitAccess` and `SPV_KHR_16bit_storage` directly into `capabilities_used`. This happens even when bf16 is only used in function-local or workgroup memory, and it skips the `require_any` check that other capabilities use. In `back/spv/block.rs:801`, a separate `request_type_capabilities` call for each cooperative-matrix expression is an ad hoc path next to the normal type-capability flow. Ask for the rationale, or make it the same as the f16 handling.
  4. [low] `CHANGELOG.md`: adds an empty `### Added/New Features` / `#### Naga` header at the top of Unreleased. The real entry has no `By @kvark in [#10596]`.
  5. [low] Scope/plumbing: no `wgpu-types` feature or `wgpu-naga-bridge` mapping is added, so `SHADER_BFLOAT16` is unreachable from `wgpu`. This is safe because the gating defaults to off. The description and changelog should say that this is naga-only for now. The PR description is thin (empty "Connections", "LLM used to generate code", and the "Tests demonstrate validation" box is unchecked).
- **To land:** rebase; reject bf16 comparisons in const eval and add a test for it; add snapshot tests that go through spirv-val and the MSL validation; fix the CHANGELOG (remove the stray header, add attribution); justify or fix the unconditional 16-bit-storage capabilities.
- **Depth:** targeted. I read all validator, front-end, const-eval and capability changes. I skimmed the SPIR-V and MSL writers. I did not check the MSL `simdgroup_bfloat8x8` codegen against the Metal spec, or the SPIR-V instructions against the full `SPV_KHR_bfloat16` allowed-instruction list (for example, whether `OpSelect` on bf16 is legal; the validator still accepts `select` on bf16).

**Deeper review ([#10596](https://github.com/gfx-rs/wgpu/issues/10596): Support BF16 type storage and cooperative matrix operations):**

> - **Open questions from the first pass:**
>   1. Review the parts the first pass skipped: the MSL and HLSL backends, and the frontends.
>   2. Can bf16 reach a backend that cannot express it, without a validation error?
> - **Answers:**
>   1. **[done]**
>      - **HLSL:** `Writer::write` returns `UnsupportedScalar(BF16)` at the start if `back::uses_bfloat16` is true (`naga/src/back/hlsl/writer.rs:330-332`). `write_literal` and `to_hlsl_str` also return errors. The `unreachable!()` in `hlsl/conv.rs:14` is reached only after that early return, so it is safe.
>      - **GLSL:** same pattern, in `Writer::new` (`glsl/writer.rs:65-67`).
>      - **MSL:**
>        - It gates on `lang_version >= (3,1)` (`msl/writer.rs:4577-4581`).
>        - Scalars map to `bfloat` (`msl/writer.rs:572-575`), vectors to `metal::bfloatN`, and cooperative matrices to `metal::simdgroup_bfloat8x8`.
>        - A literal is written as `bfloat(<f32>)`.
>        - Casts are written as `static_cast<bfloat…>`. The validator never allows a bitcast to or from bf16, so `as_type` is not used.
>        - A tight `vec3<bf16>` struct member goes through `should_pack_struct_member` (`msl/writer.rs:637-641`, width 2), which gives `packed_bfloat3`.
>        - I did not check `packed_bfloat3`, `simdgroup_bfloat8x8`, or a mixed-type `simdgroup_multiply_accumulate` (bf16 A/B with f32 C) against the Metal spec. This is unknown.
>      - **`uses_bfloat16`** (`back/mod.rs:47-68`) checks the type arena, plus `As{kind: BFloat}` and `Literal::BF16` in function and entry-point expressions. Every other bf16 value comes from an arena type, so this is complete for emitted code. It does not scan `global_expressions`, but backends emit only the named constants, and those have arena types.
>      - **WGSL frontend:**
>        - `bf16` is gated by `enable wgpu_bfloat16` (`front/wgsl/parse/conv.rs:577-579`).
>        - Abstract numbers convert automatically to bf16. No concrete type does (`front/wgsl/lower/conversion.rs:485-488`).
>        - `texture_2d<bf16>` is rejected, because sample types must have width 4 (`front/wgsl/lower/mod.rs:2922`).
>      - **GLSL frontend:** it has no bf16 syntax. Only `type_power` changed.
>      - **SPIR-V frontend:** it is not changed. A bf16 `OpTypeFloat` has 4 words, and `parse_type_float` calls `inst.expect(3)` (`front/spv/mod.rs:2198`), so it fails with an operand-count error. It is not misread as f16. The error message is not specific, but the behavior is safe.
>      - **Validator:** it rejects bf16 for unary negate, all arithmetic, bitwise and comparison binaries, Math functions (the overload lists contain no bf16), derivatives, relational functions, subgroup ops (`valid/function.rs` kind lists), atomics (`valid/type.rs:491+`), overrides (`valid/mod.rs:721-732`), varyings (`valid/interface.rs:820`), and immediates. `select` on bf16 is still allowed. That is legal: `SPV_KHR_bfloat16` lists `OpSelect` as allowed (I checked the registry text).
>      - **wgpu-core:** wgpu-core and `wgpu-naga-bridge` never set `SHADER_BFLOAT16`, so the validator rejects bf16 on every wgpu path. Only direct naga users (for example naga-cli, which uses `Capabilities::all()`) can reach the backends.
>   2. **[confirmed: one gap, IR only]** The `As` arm of the validator (`naga/src/valid/expression.rs:1331-1358`) accepts a **matrix** source. `As { expr: <mat2x2<f32>>, kind: BFloat, convert: Some(2) }` passes, because `(Sc::F32, Sc::BF16)` is allowed and `check_width(BF16)` passes. The result is a `mat2x2<bf16>`, which `valid/type.rs:445` rejects as an arena type, but here it is only a value resolution. The backends then do this:
>      - **MSL:** writes `metal::bfloat2x2(m)` (`msl/writer.rs:3013-3024` → `put_numeric_type`). Metal has no bfloat matrix types as far as I know (not verified), so the output does not compile.
>      - **WGSL:** writes `mat2x2<bf16>(m)`, and the WGSL frontend then rejects it.
>      - **SPIR-V:** declares an `OpTypeMatrix` of bf16 columns, then returns `Error::Validation("Matrices must be floats")` (`spv/block.rs`, `write_as_expression`). The error is clean, but it comes from the backend.
>      - **HLSL/GLSL:** reject it cleanly.
>
>      WGSL cannot produce this, because writing `mat2x2<bf16>` adds a rejected arena type. Only hand-built IR can, for example `ShaderSource::Naga` with the capability on, or other naga users. Fix: in the `As` arm, reject `Ti::Matrix` when either kind is `BFloat`, and add a test.
>
>      I found no other path from WGSL, GLSL, or SPIR-V input to a bf16 value in a backend that cannot express it without a validation or backend error.
> - **New findings:**
>   1. [medium] The matrix `As` validator gap from answer 2 (`valid/expression.rs:1331-1351`). This is a one-line fix.
>   2. [low] Image sampled `kind: BFloat` is not checked by the validator (`valid/type.rs:909-938` checks no sampled kind). This gap already exists for `Bool`/abstract kinds. Hand-built IR would hit `unreachable!()` in `wgpu-core/src/validation.rs:928` (layout derivation). WGSL cannot produce it. This is not new to the PR, but the PR widens it.
>   3. [low] AbstractFloat → bf16 const conversion goes through f32 (`proc/constant_evaluator.rs:2518-2526`). This rounds twice and can be wrong by 1 ULP at halfway points. A value above the bf16 maximum becomes `inf`, which `check_literal_value` reports as a validation error, not as a const-eval error at the source location.
>   4. [nit] The message of the new `unreachable!` in `spv/image.rs:326-328` says "sampled image", but the operand is the coordinate component type.
> - **Verdict change:** none. "Needs a bit of work" stays. Add the matrix-`As` rejection to the list of things to do before landing.
> - **Move-along action change:** none.
>
> ---

#### [#10597](https://github.com/gfx-rs/wgpu/issues/10597): naga: make Handle::from_usize public ([@kuntal-devrat](https://github.com/kuntal-devrat))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-10-31.
- **Waiting:** 30 days, since 2026-10-31 (author pushed after the last review contact). Last review contact: 2026-10-16, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; The code is small, but a maintainer must decide if naga makes this API public, and the change helps only one out-of-tree user.
- **Waiting on:** maintainers (jimblandy, inner-daemons, cwfitzgerald), for an API decision. The author gave the use case on 2026-10-31. No maintainer replied after that.
- **Last activity:** 2026-10-31, kuntal-devrat, force-pushed and wrote the use case in a comment. The timeline shows no draft change. The PR was ready and open before the 2026-11-20 cutoff, so the earlier pass missed it.
- **Approvals:** inner-daemons (COLLABORATOR, 2026-10-14, before the force-push). The review decision is `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green.
- **Summary:** Changes `naga::Handle::from_usize` from `pub(super)` to `pub`, adds a `# Panics` doc section, changes the panic text to "Handle index overflows", and adds three unit tests. Fixes [#10088](https://github.com/gfx-rs/wgpu/issues/10088). The use case is a downstream `Index` impl that packs a handle into a slice pointer and must convert `Handle -> usize -> Handle`.
- **Findings:**
  1. [medium] Design decision, not a code defect. In [#10088](https://github.com/gfx-rs/wgpu/issues/10088), jimblandy (2026-10-14) objects: easy conversion between handles and indices weakens the value of `Handle`. He proposes `HandleVec`, `HandleSet` or a new `HandleMap`. cwfitzgerald (2026-10-14) asks for the exact use case and says he would accept [#10597](https://github.com/gfx-rs/wgpu/issues/10597) if necessary. inner-daemons (2026-10-22) supports the change. The author's use case is a convenience in an `Index` impl, not a need that has no other solution.
  2. [low] `naga/src/arena/handle.rs:112` The new panic text "Handle index overflows" is also the text for arena insertion overflow (`Arena::append` and others in `arena/mod.rs` call `from_usize`). The old text "Failed to insert into arena" was more specific for that path.
  3. [low] The PR template boxes "automatically created by an Agent" and "description automatically written by an Agent" are both checked. The LLM section says the change was made "under the contributor's direction and review".
- **To land:** a maintainer decision (public, or a `HandleMap` alternative, or close); rebase for the `CHANGELOG.md` conflict; member approval.
- **Move-along action:** Ask jimblandy to decide yes or no in [#10088](https://github.com/gfx-rs/wgpu/issues/10088) with the use case from 2026-10-31; close the PR if the answer is no.
- **Depth:** full

#### [#10600](https://github.com/gfx-rs/wgpu/issues/10600): refactor(naga spv-out): Add wrapped function preamble helper ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-17.
- **Waiting:** 35 days, since 2026-10-26 (author pushed after the last review contact). Last review contact: 2026-10-13, Vecvec, comment.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A refactor with green CI that needs one review.
- **Waiting on:** reviewer (jimblandy is assigned and has not reviewed). GitHub `reviewDecision` is `REVIEW_REQUIRED`.
- **Last activity:** 2026-11-17, andyleiserson, force push that rebases onto trunk and converts the `hit_object.rs` calls. No comment with it.
- **Approvals:** none
- **CI:** green (65 pass, 2 neutral, 1 skipped).
- **Summary:** Adds `write_function_signature` and `write_wrapped_function_signature` in `spv/helpers.rs`. They emit `OpFunction`, the `OpFunctionParameter`s and, with `WriterFlags::DEBUG`, `OpName`s for the function and its parameters. The div/mod, std140-conversion, `matCx2` column, ray-query, ray-pipeline and hit-object helpers use them, and the ray helper in `spv/ray/mod.rs` is removed. Most of the 43 changed files are SPIR-V snapshot churn from new debug names and a different ID order. The PR prepares four external-texture helpers that come later.
- **Findings:**
  1. [medium] `naga/src/back/spv/ray/query.rs` in [#10697](https://github.com/gfx-rs/wgpu/issues/10697) (`write_ray_query_get_current_t_max`) calls the old `write_function_signature(&[...], ret)`. This PR removes that signature, so [#10697](https://github.com/gfx-rs/wgpu/issues/10697) does not compile after this PR lands. This is a landing-order item, not a defect of this PR. (From code; the merge also has textual conflicts that come from [#10697](https://github.com/gfx-rs/wgpu/issues/10697) against trunk.)
  2. [low] `naga/src/back/spv/writer.rs:925`, `:1151` The `format!("{:?}_from_std140", ...)` and `format!("{:?}_get_column", ...)` debug names are built also when `WriterFlags::DEBUG` is off. The cost is small and occurs once for each wrapped type.
  3. [low] The function ID is allocated after the caller's type lookups, and the ray helpers get new `OpName`s. This gives ID-order churn in about 40 SPIR-V snapshots, with no behavior change. A textual conflict with [#10957](https://github.com/gfx-rs/wgpu/issues/10957) in `naga/tests/out/spv/wgsl-operators.spvasm` follows from this; the PR that lands second regenerates the snapshot.
  4. [low] PR template: all checklist boxes are unchecked. The agent-disclosure lines are left in the HTML comment and not filled in. "LLM Use?" says "No".
- **To land:** a review from jimblandy (or another member). Release (in about one week): can land before it; it is a refactor with no user-visible change and needs no changelog entry.
- **Move-along action:** ask jimblandy to review; the code compiles on trunk and CI is green.
- **Depth:** full for `helpers.rs`, `writer.rs` and `spv/ray/*`. I compared the new head with the old head with `git range-diff`: the only source change is the 5 `hit_object.rs` call conversions. I did not read the snapshot files line by line.

#### [#10609](https://github.com/gfx-rs/wgpu/issues/10609): naga: Support GLSL matrix interfaces and column component access ([@rleux](https://github.com/rleux))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-09.
- **Waiting:** 21 days, since 2026-11-09 (author pushed after the last review contact). Last review contact: 2026-10-14, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; It fixes GLSL matrix interfaces; the diff is about 600 lines in 17 files.
- **Waiting on:** other reviewer (inner-daemons, requested since 10-14)
- **Last activity:** 2026-11-09, rleux, force push. 4 days.
- **Approvals:** none
- **CI:** green (66 pass); mergeable
- **Summary:** In the GLSL frontend, this PR allows component and swizzle access through a matrix column (`m[0].y`, `m[1].xz = ...`). It splits matrix stage inputs and outputs into column vectors. The rewritten `arg_type_walker` assigns locations recursively, so locations are correct for arrays and blocks, and dvec3/dvec4 take 2 locations.
- **Findings:**
  1. [medium] `naga/src/front/interpolator.rs:52` `apply_default_interpolation` is shared with the SPIR-V frontend. With `sampling.get_or_insert(Center)`, the SPIR-V frontend now keeps a `Centroid`/`Sample` decoration when there is no interpolation decoration. Before, it replaced the sampling with `Center`. The doc comment now describes the new behavior. The PR description and CHANGELOG do not mention the SPIR-V frontend, and no SPIR-V-input test covers it. (Reasoned from code, not run.)
  2. [low] `naga/src/front/glsl/functions.rs:1500-1506` The location is incremented with `checked_add` after every leaf, also after the last one. So `layout(location=4294967295) in float x;` fails with "interface location overflow", although one location fits. The new test uses `mat2` at that location, which correctly overflows, so the false positive has no test.
  3. [low] `naga/src/front/glsl/parser/declarations.rs:545` In/out blocks now default to `Std430` instead of `Std140`. The description does not explain this. It changes IR struct offsets and spans for interface blocks.
  4. [low] `CHANGELOG.md:246-247` The two new entries have no `By @rleux in #10609` attribution.
- **To land:** Add the CHANGELOG attribution. Mention the SPIR-V frontend sampling change, or limit it to the GLSL path. Optionally fix the last-location overflow. inner-daemons (or another reviewer) must review.
- **Move-along action:** ping inner-daemons for review, or reassign. The GLSL frontend has low priority for them.
- **Depth:** targeted (I read all `naga/src` changes again; I skipped the snapshot outputs and parser test bodies, except the overflow test)

#### [#10661](https://github.com/gfx-rs/wgpu/issues/10661): naga: Fix process_overrides panic on anonymous overrides ([@SAY-5](https://github.com/SAY-5))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-16.
- **Waiting:** 14 days, since 2026-11-16 (author pushed after the last review contact). Last review contact: 2026-10-23, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance high; About 50 lines that fix a naga panic on untrusted shaders; it needs a snapshot test and a rebase.
- **Waiting on:** author (SAY-5). The author rebased on 2026-11-16 and asked for review again, but did not add the snapshot test that inner-daemons requested on 2026-10-22.
- **Last activity:** 2026-11-16, SAY-5, rebase and review request.
- **Approvals:** none (CHANGES_REQUESTED from inner-daemons)
- **CI:** green (head deaf606). There is a merge conflict (`dirty`, probably CHANGELOG).
- **Summary:** In `process_overrides`, the inner "catch up to override h" loop now skips `process_override` for anonymous overrides (only their `init` is adjusted), as the final loop already did. This fixes the `unreachable!()` panic ([#10660](https://github.com/gfx-rs/wgpu/issues/10660)). `override_map` changes from `HandleVec` to `FastHashMap`, because skipped entries leave gaps.
- **Findings:**
  1. [medium] A snapshot test was requested and is missing. Only `naga/tests/naga/validation.rs` `override_in_array_size_expression` was added.
  2. [low] `naga/src/back/pipeline_constants.rs` ~213: `new_h` is not reset per iteration. If the target override `h` were itself anonymous, `new_h.unwrap()` would silently return the previous named override's constant (or panic). Today no `Expression::Override` points at an anonymous override, so this is latent. Setting `new_h = None` in the anonymous arm, or adding a `debug_assert`, would make it robust.
  3. [low] The anonymous/named `match` is now copied in both loops. A small helper would remove the duplication.
  4. [low] `process_function` still indexes `override_map[&h]`. That keeps the old panic-on-missing behavior and is acceptable.
- **To land:** add a snapshot (`naga/tests/in/wgsl/...`) that covers an array size expression before another override, then rebase.
- **Move-along action:** ping author (SAY-5) about the requested snapshot test. If the author does not reply, take over (the change is about 50 lines).
- **Depth:** full

**CI and status check ([#10661](https://github.com/gfx-rs/wgpu/issues/10661): naga: Fix process_overrides panic on anonymous overrides):**

> - **Open questions from the first pass:** full CI.
> - **Answers:**
>   1. [confirmed] 69 check runs: 66 success, 2 neutral, 1 skipped. No failure. Head deaf606. `dirty` (conflict).
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none

#### [#10676](https://github.com/gfx-rs/wgpu/issues/10676): [naga] Check out-of-bounds `let` indices at runtime instead of rejecting them ([@ilyas-mallah](https://github.com/ilyas-mallah))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (author replied after the last review contact). Last review contact: 2026-11-14, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; The validator relaxation needs a careful naga back-end audit and an override fix, and it fixes valid WGSL that naga rejects today ([#4390](https://github.com/gfx-rs/wgpu/issues/4390), [#6396](https://github.com/gfx-rs/wgpu/issues/6396)).
- **Waiting on:** maintainer. The author asked jimblandy (assigned) on 2026-11-30 to review. inner-daemons is the requested reviewer. The author must still fix the `process_overrides` folding (finding 5) and note the API removal in the CHANGELOG.
- **Last activity:** 2026-11-30, ilyas-mallah (author), comment to jimblandy: the PR fixes [#6396](https://github.com/gfx-rs/wgpu/issues/6396) (filed by jimblandy) together with [#4390](https://github.com/gfx-rs/wgpu/issues/4390); the first commit stops the back ends from trusting a known index, so relaxing the validator does not open [#6396](https://github.com/gfx-rs/wgpu/issues/6396); trunk is merged as of 2026-11-14. The last maintainer activity was 2026-11-14, inner-daemons, who deleted the policy-question comment. The hostile third-party comment of 2026-10-28 is still there.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** green (head 02ceb1e, a merge of trunk on 2026-11-14; 66 pass, 2 neutral, 1 skipped)
- **Summary:** The validator no longer rejects `Access` with a constant out-of-range or negative index, because a WGSL `let` is not a const-expression ([#4390](https://github.com/gfx-rs/wgpu/issues/4390), [#6396](https://github.com/gfx-rs/wgpu/issues/6396)). Back ends (SPIR-V, GLSL, HLSL, MSL, WGSL) now replace a known out-of-range index with a valid one, and the bounds-check policy decides the runtime behavior. Const or override errors move to the WGSL and GLSL front ends and `process_overrides`. CTS access tests move to test.lst.
- **Findings:**
  1. [high] This is a security-sensitive relaxation of a naga validation check. The audit of 2026-11-06 traced SPIR-V, MSL, HLSL and GLSL for the paths that wgpu uses and found each back end safe (SPIR-V pointer chains, MSL `min`/guard, HLSL `min` or replacement, GLSL replacement; binding arrays are `Unchecked` on trunk already). It still needs a teoxoy or jimblandy-level review, and a check of the paths the diff does not touch, such as input from the SPIR-V and GLSL front ends.
  2. [medium] Policy question: the description reads as LLM-written. The "LLM Use" section only says that Claude Code "helped". inner-daemons deleted his question on 2026-11-14 and said that the substance stays. The author has not answered.
  3. [medium] `naga/src/valid/expression.rs`: removing `ExpressionError::NegativeIndex` breaks the public API, and the CHANGELOG does not mention it.
  4. [low] `naga/src/proc/index.rs` `known_out_of_bounds_replacement` returns `Some(0)` for a negative index into a runtime-sized array. Under `Unchecked` this reads element 0 instead of being UB, which is acceptable, but the doc comment should say so (SPIR-V uses `u32::MAX` for the same case).
  5. [medium, from code] `naga/src/back/pipeline_constants.rs:476-485` Valid shaders fail at pipeline creation when the module uses an override. `process_function` classifies the `let` initializer as `Const`, and `try_eval_and_append(Access{Compose, Literal 9})` const-evaluates the access. `ConstantEvaluator::access` returns `InvalidAccessIndex` (`naga/src/proc/constant_evaluator.rs:2351`), and the fallback at `:1180-1188` handles only `NotImplemented` and `InvalidBinaryOpArgs`. The PR's `override_index_bounds` test indexes a storage global, so it does not catch this. Fix: append the access as a runtime expression when the evaluator fails on an `Access`, and add a test with an override.
  6. [low, pre-existing class] The binding-array size lookup (MSL `put_dynamic_array_max_index`, `naga/src/back/msl/writer.rs:1799`; SPIR-V `OpArrayLength` chain, `naga/src/back/spv/index.rs:143`) uses the index before replacement. This adds no new capability, because a runtime out-of-range binding-array index is already unchecked on trunk. Apply the replacement there, or document it.
  7. [low] Constant 64-bit indices are no longer rejected (`naga/src/valid/expression.rs:425`), and `known_out_of_bounds_replacement` returns `None` for them. Suggest one test with `SHADER_INT64`.
  8. [info] There are no snapshots for binding arrays, uniform matCx2, workgroup or private memory, or overrides.
- **To land:** a maintainer audits the index-emission paths for the relaxed validator. The author fixes finding 5 and adds an override test. The author answers the LLM-policy question. Note the API removal in the CHANGELOG.
- **Move-along action:** review the PR yourself or assign a naga back-end reviewer (teoxoy or jimblandy; jimblandy is assigned and was pinged on 2026-11-30). Tell the author to fix finding 5.
- **Depth:** targeted (2026-11-06 and 2026-11-13): the validator, `proc/index.rs`, the SPIR-V index/block changes and the HLSL/MSL replacement sites. Skipped: the GLSL/WGSL writers, the front-end error moves and the snapshots. Not re-reviewed on 2026-11-30 (no new code).

#### [#10694](https://github.com/gfx-rs/wgpu/issues/10694): fix(wgsl-in): NotInScope error for `rayQueryGenerateIntersection` argument ([@DouglasDwyer](https://github.com/DouglasDwyer))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; mergeable; CI red (1 failed); last update 2026-10-21.
- **Waiting:** 40 days, since 2026-10-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance normal; A small scope fix that needs one review and one CI rerun.
- **Waiting on:** maintainer (assigned jimblandy; no review yet)
- **Last activity:** 2026-10-21, DouglasDwyer, opened the PR (the 2026-10-28 update has no comment or review, so it is probably the assignment). 16 days.
- **Approvals:** none
- **CI:** red, not related. "Validate: SPIR-V/GLSL/DOT/WGSL" failed after 8 s in step "Install Vulkan SDK" with curl exit 56 (network). All other checks are green.
- **Summary:** Flushes the emitter before the `GenerateIntersection` `RayQuery` statement, so that a `hit_t` such as `candidate.t` is emitted before it is used. This uses the same pattern as `rayQueryInitialize`. Adds a validation regression test and a CHANGELOG entry.
- **Findings:**
  1. [low] `naga/tests/naga/wgsl_errors.rs:5238` The test doc comment says "Previously, ...", which describes history instead of the current behavior. This is a nit and does not block.
- **To land:** rerun the failed infra job, then approve.
- **Move-along action:** merge (rerun the SPIR-V validate job, then approve and queue)
- **Depth:** full

#### [#10697](https://github.com/gfx-rs/wgpu/issues/10697): feat(naga, wgsl): Add `rayQueryGetCurrentTMax` function for ray queries ([@DouglasDwyer](https://github.com/DouglasDwyer))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-10-28.
- **Waiting:** 33 days, since 2026-10-28 (no author action after the last review contact). Last review contact: 2026-10-28, Vecvec, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs a decision on a non-standard builtin.
- **Waiting on:** maintainer (jimblandy assigned: design decision and review), then author (rebase)
- **Last activity:** 2026-10-28, Vecvec, commented that the PR uses the less strict init tracking from [#10735](https://github.com/gfx-rs/wgpu/issues/10735), so it does not match the current tracking. No author reply. 9 days.
- **Approvals:** none
- **CI:** green (on the 2026-10-22 head). The PR has merge conflicts (`dirty`).
- **Summary:** Adds a new wgpu-only WGSL builtin, `rayQueryGetCurrentTMax(&rq) -> f32`, and a new IR expression `RayQueryGetCurrentTMax`. It returns the committed `t`, or the tracked `t_max` if there is no committed hit. It is lowered for SPIR-V (helper function), HLSL (`CommittedRayT()`) and MSL (helper and `t_max` tracker). The PR includes snapshot tests, validation tests, a GPU test (`ray_tracing/current_t_max`), docs and a CHANGELOG entry.
- **Findings:**
  1. [medium] Design: this adds a new non-standard builtin and IR variant to the `wgpu_ray_query` extension. A maintainer should decide whether to accept the API and its name. HLSL calls it `CommittedRayT`, and GLSL uses `rayQueryGetIntersectionTEXT(committed)`. The alternative, a return value from `rayQueryGenerateIntersection`, was considered and rejected in the description.
  2. [medium] `naga/src/back/mod.rs:298` `bake_ref_count` returns the default of 2 for the new expression, so the HLSL and MSL writers inline it at its use site. The expression reads mutable ray-query state. If an unnamed use comes after a statement that mutates `rq` (for example a `Call` that runs `rayQueryGenerateIntersection` between emit and use), HLSL/MSL read the new value and SPIR-V reads the old one. It should bake at ref count 1, like `Load`. `RayQueryGetIntersection` has the same problem on trunk.
  3. [medium] `naga/src/back/spv/ray/query.rs` (new `write_ray_query_get_current_t_max`) The PR does not compile after [#10600](https://github.com/gfx-rs/wgpu/issues/10600) lands, because the helper signature changes (see Ordering). It also repeats the committed-`t` branch from the GenerateIntersection helper and could share it.
  4. [low] Init-tracking semantics: Vecvec says the PR follows the [#10735](https://github.com/gfx-rs/wgpu/issues/10735) model, not the current one. Someone must confirm that the "returns 0.0 if not initialized" contract in `wgpu/src/documentation/extensions/ray_tracing.rs` and `wgpu-types/src/shader.rs` is the intended one. The author has not replied.
  5. [low] The GPU test `single_hit` generates a second hit after a commit. On Vulkan this needs the fix from [#10698](https://github.com/gfx-rs/wgpu/issues/10698), which is on trunk.
- **To land:** a maintainer decision on the API; a rebase; adaptation to [#10600](https://github.com/gfx-rs/wgpu/issues/10600) if that lands first; baking of the expression (or a reasoned answer on why it is not needed); an answer to Vecvec's init-tracking note.
- **Move-along action:** decide whether `rayQueryGetCurrentTMax` is an API we want in the `wgpu_ray_query` extension (and ping jimblandy, who is assigned)
- **Depth:** targeted (I read the IR, wgsl-in, validator, the spv/hlsl/msl lowering, the tests and the docs. I did not read the generated snapshot files line by line.)

**Deeper review:** see the block under [#10600](https://github.com/gfx-rs/wgpu/issues/10600).

#### [#10796](https://github.com/gfx-rs/wgpu/issues/10796): fix(hlsl-out): handle overflowing storage buffer offsets ([@kuntal-devrat](https://github.com/kuntal-devrat))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-09.
- **Waiting:** 21 days, since 2026-11-09 (no author action after the last review contact). Last review contact: 2026-11-09, inner-daemons, review approved.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; The diff is small and approved, but the naga panic occurs only with overflow checks on, and in release builds the wrap stays inside the same bound buffer.
- **Waiting on:** author, for a rebase and for the inline request from inner-daemons (2026-11-09). Then a member approval.
- **Last activity:** 2026-11-09, inner-daemons, approved and assigned self. The timeline shows no draft change. The PR was ready before the 2026-11-20 cutoff, so the earlier pass missed it.
- **Approvals:** inner-daemons (COLLABORATOR, 2026-11-09). The review decision is `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green.
- **Summary:** Fixes [#10753](https://github.com/gfx-rs/wgpu/issues/10753). In the HLSL back end, a constant index into a runtime-sized storage array computes `stride * index` as `u32`. A large index panics with overflow checks and wraps to an in-bounds offset without them. The PR uses `checked_mul`; on overflow it adds `SubAccess::OutOfBounds`, and `write_storage_address` then writes the full address as `4294967295`. Adds an HLSL snapshot test.
- **Findings:**
  1. [medium] `naga/src/back/hlsl/storage.rs:142` (from code) Only the multiply is checked. `write_storage_address` writes the other terms as a `+` chain in the HLSL source (struct member offset, dynamic buffer offset, `index*stride`). Their sum can still wrap in 32-bit HLSL arithmetic. Example: `struct S { a: u32, data: array<u32> }` with `s.data[1073741823]` gives `4+4294967292`, which wraps to `0`, an in-bounds address. The description says that the fix "stops a dynamic buffer offset or another term ... from wrapping"; that is true only when one term overflows by itself. This can be a follow-up, but the description should not claim more than the code does.
  2. [low] `naga/src/back/hlsl/storage.rs:135` `4294967295` is not 4-byte aligned. `ByteAddressBuffer` loads and stores expect a 4-byte-aligned address. The D3D range check makes the access out of bounds for buffers below 4 GiB, but `0xFFFFFFFC` is a safer value. Not checked on hardware.
  3. [low] `naga/tests/in/wgsl/storage-buffer-offset-overflow.wgsl` inner-daemons asked for a comment in the test or an issue-number file name (`10753-...`). Not done.
  4. [low] Agent-disclosure boxes: "created by an Agent" and "description written by an Agent" are both checked. The LLM section says the author reviewed the diff.
- **To land:** rebase for the `CHANGELOG.md` conflict; add the test comment or rename the test; correct the description about other terms (or fix finding 1); member approval.
- **Move-along action:** Ask the author to rebase and answer the inline comment; mention finding 1 as a follow-up.
- **Depth:** full

#### [#10800](https://github.com/gfx-rs/wgpu/issues/10800): Fix [#10736](https://github.com/gfx-rs/wgpu/issues/10736) by removing the wg_memory_sizes logic ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-22.
- **Waiting:** 10 days, since 2026-11-20 (author replied after the last review contact). Last review contact: 2026-11-20, cwfitzgerald, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; It changes the MSL output of every Metal shader that uses workgroup memory, it needs the draft [#11046](https://github.com/gfx-rs/wgpu/issues/11046) to avoid a large slowdown, and only hardware tests can show it is safe, while the bug it fixes (threadgroup sizes from reflection) has a limited audience.
- **Waiting on:** author and [#11046](https://github.com/gfx-rs/wgpu/issues/11046). matthargett (2026-11-21) recommends to merge it together with [#11046](https://github.com/gfx-rs/wgpu/issues/11046) (draft, "Naga zero init pass", by inner-daemons) or after it. inner-daemons agreed on 2026-11-22 ("Lets try to get [#11046](https://github.com/gfx-rs/wgpu/issues/11046) merged first"). The head `44d19fc4a` also has no hardware retest (finding 2). cwfitzgerald is assigned.
- **Last activity:** 2026-11-22, inner-daemons, pushed `44d19fc4a` and agreed to land [#11046](https://github.com/gfx-rs/wgpu/issues/11046) first. On 2026-11-21, matthargett retested `b6f2bceb2` on A10X and A12.
- **Approvals:** none
- **CI:** green, including all Mac jobs.
- **Summary:** The MSL backend declares the workgroup variables of an entry point (or of the task/mesh wrapper) as fields of one function-local `threadgroup struct`, sorted by alignment, and binds a reference for each variable. Variables whose type contains a packed vec3, or a matrix before MSL 3.0, are stored as `uint4`/`ulong4` arrays in the struct and are read through `reinterpret_cast`. The Metal HAL drops `wg_memory_sizes` and all `set*ThreadgroupMemoryLength` calls. A new `workgroup-memory-layout` snapshot and a Metal GPU test (`tests/tests/wgpu-gpu/shader/workgroup_memory_layout.rs`) cover mixed types, a padded struct, an override-sized array and several entry points.
- **Findings:**
  1. [high] Performance regression without [#11046](https://github.com/gfx-rs/wgpu/issues/11046). matthargett measured on A12 that invocation 0 zeroes whole aggregates in static storage. GPU time on three real kernels went up by 2.4x to 6.2x. With [#11046](https://github.com/gfx-rs/wgpu/issues/11046) on top, all A12 kernels are as fast as trunk or faster. On A10X, `light_grid` is still 23% slower with both PRs. [#11046](https://github.com/gfx-rs/wgpu/issues/11046) is a draft. Do not merge this PR before [#11046](https://github.com/gfx-rs/wgpu/issues/11046).
  2. [medium] `naga/src/back/msl/writer.rs:8707-8793` The last commit `44d19fc4a` moves the untyped `uint4` storage into the shared struct. matthargett tested `b6f2bceb2`, where the untyped storage was a separate `threadgroup uint4 x[N]`. He reported on 2026-11-21 that A10X crashes on "Static threadgroup storage that contains `packed_uint3`" in every form he tried, and that only a bare `uint4` array compiled. The new form (a `uint4` array as a struct member) is not tested on A10X. Ask for a retest at the head.
  3. [low] `naga/src/back/msl/writer.rs:8735-8752` Total size, from code. wgpu-core rounds each workgroup variable up to 16 bytes (`wgpu-core/src/validation.rs:1544`). With the descending-alignment sort, the struct has no padding between members, and `uint4` arrays round to 16 bytes. Only a struct with a 32-byte alignment (64-bit vec3/vec4) can get up to 16 bytes of tail padding past the validated sum. There is no near-limit test, which matthargett asked for on 2026-11-21.
  4. [low] `reinterpret_cast` between `uint4` storage and a typed struct is type punning. Metal accepts it in practice, and the A10X/A12 tests passed with it. It is noted only for reviewers.
  5. [low] `CHANGELOG.md` The entry is under naga only. The Metal HAL no longer calls `setThreadgroupMemoryLength`, so passthrough MSL with `[[threadgroup(n)]]` arguments still gets 0 bytes, as on trunk. lexoliu ([#10673](https://github.com/gfx-rs/wgpu/issues/10673)) said on 2026-11-29 that this covers his case, because his passthrough shaders come from naga. A Metal changelog line would help other passthrough users.
  6. [low] Process: the agent-disclosure lines are absent. "LLM Use?" says an LLM wrote the code and the author checked it.
- **To land:** land [#11046](https://github.com/gfx-rs/wgpu/issues/11046) first; an A10X and A12 retest at the head; a member review; optional near-limit test.
- **Move-along action:** Ask matthargett to retest the head `44d19fc4a` on A10X, and treat [#11046](https://github.com/gfx-rs/wgpu/issues/11046) as a blocker for this PR.
- **Depth:** targeted (read all non-snapshot code, the new MSL snapshot for `workgroup-memory-layout`, and the full conversation. Skimmed the SPIR-V, GLSL and HLSL snapshots. Did not inspect [#11046](https://github.com/gfx-rs/wgpu/issues/11046).)

#### [#10811](https://github.com/gfx-rs/wgpu/issues/10811): [naga msl-out] Fix clip distances in mesh shader vertex outputs ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; The diff is about 25 lines of naga code with a snapshot, and it fixes MSL output only for mesh shaders, which are experimental.
- **Waiting on:** maintainer, for a review. Nobody is requested or assigned.
- **Last activity:** 2026-11-21, inner-daemons, pushed `2a9dd90ac` (moves `[[clip_distance]]` before the array size) and marked the PR ready for review.
- **Approvals:** none.
- **CI:** green. `Validate: MSL` passes, so the Metal compiler accepts the new snapshot.
- **Summary:** Two fixes in the MSL mesh shader output. The `[[clip_distance]]` attribute now goes before the array size (`float clip_distances [[clip_distance]] [2];`), as the non-mesh MSL output does. The copy from the threadgroup vertex struct to the mesh vertex output copies constant-size arrays element by element, because the source is a wrapped struct (`.inner[j]`) and the target is a raw array. Adds a `mesh-shader-clip-distances` snapshot for WGSL, SPIR-V and MSL.
- **Findings:**
  1. [low] `naga/src/back/msl/mesh_shader.rs:365` The element-by-element copy applies to every constant-size array member of the vertex output. Today only `clip_distances` can be an array there, so this is correct. It is not a defect.
  2. [low] [#11063](https://github.com/gfx-rs/wgpu/issues/11063) adds `naga/tests/in/wgsl/clip-distances-mesh-shader.wgsl` (targets WGSL and HLSL), and this PR adds `naga/tests/in/wgsl/mesh-shader-clip-distances.wgsl` (targets WGSL, SPIR-V and Metal). The two inputs are almost the same. After both land, one input with all targets is better.
  3. [low] The agent-disclosure boxes are left in the comment. The LLM section says that an LLM found the bug and wrote the code, and the author reviewed it.
- **To land:** rebase for the `CHANGELOG.md` conflict; member review.
- **Move-along action:** Review the 25-line change; ask for a rebase.
- **Depth:** full

#### [#10873](https://github.com/gfx-rs/wgpu/issues/10873): Plumbing for external textures in SPIR-V backend ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-17.
- **Waiting:** 24 days, since 2026-11-06 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; It needs a small rebase and a review of about 1000 changed lines.
- **Waiting on:** maintainer (no reviewer assigned or requested), then author (rebase).
- **Last activity:** 2026-11-07, andyleiserson, force push. 6 days.
- **Approvals:** none
- **CI:** green; has conflicts (`naga/src/back/spv/writer.rs`, a small textual conflict next to the HitObject helpers from [#10311](https://github.com/gfx-rs/wgpu/issues/10311))
- **Summary:** Part of the external texture work for Vulkan ([#4386](https://github.com/gfx-rs/wgpu/issues/4386), Firefox bug 2008705). One WGSL `texture_external` global becomes four SPIR-V globals (three planes and a params uniform buffer at bindings +0..+3, as the Vulkan HAL lays them out), and one function argument becomes four SPIR-V parameters. Commit 1 refactors binding lookup into `Writer::resolve_global` with a `ResolveGlobal` enum and moves the binding-array size override there. Commit 2 adds the external texture variants, declarations, prelude loads (params are loaded and converted from the std140 type), and call-argument expansion through a new `Function::parameter_offsets`. Image expressions on external textures are not supported yet.
- **Findings:**
  1. [low] `naga/tests/naga/snapshots.rs:26` The temporary `allowed_capabilities |= TEXTURE_EXTERNAL` runs after the GLSL and HLSL `&=`, so it also allows the capability for snapshots that target GLSL. It is disclosed as a temporary hack. A `TODO` with an issue link would help track removal.
  2. [low] `naga/src/back/spv/writer.rs:584` `assert!(b.external_texture)` panics if a binding map entry for an external texture global does not set `external_texture`. The Vulkan HAL sets it (`wgpu-hal/src/vulkan/device.rs:1537`), so wgpu is safe. A standalone naga user with a wrong binding map gets a panic, not an `Error`. Consider returning an error.
  3. [low] `naga/src/back/spv/mod.rs:408` External image expressions still reach `unreachable!` (before: `unimplemented!`). This is not reachable through wgpu: Vulkan does not advertise `Features::EXTERNAL_TEXTURE` and `spv::supported_capabilities()` does not include `TEXTURE_EXTERNAL`. (Reasoned from code.)
  4. [low] No CHANGELOG entry. This is acceptable, because the feature is not usable yet. The CHANGELOG box is unchecked. The PR template has no agent-disclosure lines. The "LLM Use?" section says an LLM generated some code and did refactoring.
- **To land:** assign a naga/spv-out reviewer; rebase on trunk (small `writer.rs` conflict); optionally address findings 1 and 2.
- **Move-along action:** assign a reviewer (for example, inner-daemons or the maintainer).
- **Depth:** full for `naga/src`; I skimmed the new snapshot outputs and relied on CI `spirv-val` for their validity.

#### [#10901](https://github.com/gfx-rs/wgpu/issues/10901): Naga coop store emit ([@Sandvoxel](https://github.com/Sandvoxel))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (no author action after the last review contact). Last review contact: 2026-11-20, inner-daemons, review approved.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; One small front-end fix with a test and one member approval are left, and the PR fixes a spv-out panic in an experimental feature (cooperative matrices).
- **Waiting on:** author (stride literal type, finding 1), then a member approval. inner-daemons approved on 2026-11-20 (after the last commit), but GitHub `reviewDecision` is `REVIEW_REQUIRED`. cwfitzgerald and inner-daemons are assigned. There was no activity after 2026-11-20.
- **Last activity:** 2026-11-20, inner-daemons (COLLABORATOR), approval, and the author's merge of trunk. Last author code activity: 2026-11-17, Sandvoxel, commit that uses `require_all`.
- **Approvals:** inner-daemons (COLLABORATOR; 2026-11-13, 2026-11-16 and 2026-11-20). GitHub still shows REVIEW_REQUIRED, so a member approval is necessary.
- **CI:** green (66 pass, 2 neutral, 1 skipped).
- **Summary:** Fixes two cooperative-matrix bugs in the SPIR-V path. (1) The WGSL front end pushed `Statement::CooperativeStore` without first flushing the emitter, so a non-constant stride was emitted after the store and spv-out panicked ("Expression [N] is not cached"). The fix flushes the emitter like `textureStore`. (2) A cooperative matrix type that appears only as an expression result is compacted out of the type arena, so spv-out did not request `SPV_KHR_cooperative_matrix` or the Vulkan memory model. The new `Writer::require_cooperative_matrix()` (`require_all` of `CooperativeMatrixKHR` and `VulkanMemoryModel`) is called from the type path and from the `CooperativeLoad` and `CooperativeMultiplyAdd` paths. The validator now checks that the store pointer and stride are in scope and that the stride is a `u32` scalar, and `CooperativeMultiplyAdd` reports the failing operand instead of always `a`. Adds a snapshot case, 4 validator tests and a GPU test.
- **Findings:**
  1. [medium, from code] `naga/src/valid/function.rs:1769-1775` with `naga/src/front/wgsl/lower/mod.rs` (coopStore lowering): the WGSL front end lowers an explicit stride with `self.expression(...)`, which concretizes an abstract integer to `i32`. So `coopStore(m, &buf[0], 16)` (no `u` suffix) gets an `i32` stride, and the new check rejects it with `InvalidCooperativeDataStride`. The extension documentation (`wgpu/src/documentation/extensions/cooperative_matrices.rs`) gives the stride as `u32`, so the front end should convert an abstract stride to `u32`. All tests use `u32` values (`16u` or `u32` variables), so CI does not show this.
  2. [low] `naga/src/valid/expression.rs:1447` `E::CooperativeLoad` checks the pointer but not the stride type. After finding 1, `coopLoad(p, 16)` and `coopStore(m, p, 16)` behave differently. Add the same `u32` check for loads.
  3. [low] `naga/src/back/spv/block.rs:2227`, `:2269` The capability request is added at each cooperative expression. A more general fix is to request capabilities when a local cooperative-matrix type ID is created. [#10596](https://github.com/gfx-rs/wgpu/issues/10596) fixes the same bug in a different way (see Dependencies).
  4. [low] `naga/src/valid/expression.rs:1468` The "report the failing operand" fix duplicates the same fix in [#10414](https://github.com/gfx-rs/wgpu/issues/10414) and gives a textual conflict with it (see Dependencies).
  5. [low] The description notes that Vulkan needs the stride to be a multiple of 16 bytes, and nothing validates this. The GPU test stays legal. This is a known follow-up, not a defect of this PR.
  6. [low] PR template: the agent-disclosure lines are not present. "LLM Use?" says Claude found the bugs and wrote the fixes and tests, and the author reviewed them.
- **To land:** convert an abstract stride to `u32` in the WGSL front end for `coopLoad`/`coopStore` (and add a test with a plain literal stride); optionally check the load stride type; a member approval. Coordinate with [#10596](https://github.com/gfx-rs/wgpu/issues/10596) and [#10414](https://github.com/gfx-rs/wgpu/issues/10414).
- **Move-along action:** ask Sandvoxel to make abstract-integer strides `u32` (finding 1); after that, approve.
- **Depth:** full for the new commits (validator, `require_all`, validation tests), on 2026-11-18. Not re-reviewed on 2026-11-30 (no new code).

#### [#10957](https://github.com/gfx-rs/wgpu/issues/10957): [naga] Implement bitcast in constant evaluator ([@szymros](https://github.com/szymros))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (author replied after the last review contact). Last review contact: 2026-11-20, andyleiserson, review commented.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; Open review questions and small fixes remain in a 200-line naga change, and it is a WGSL conformance feature (const `bitcast`) with no crash or validation hole behind it.
- **Waiting on:** maintainer. szymros answered andyleiserson's inline comments on 2026-11-21 and asked two questions (finding 2). szymros asked andyleiserson for a review again on 2026-11-30. cwfitzgerald is assigned. GitHub `reviewDecision` is `REVIEW_REQUIRED`.
- **Last activity:** 2026-11-30, szymros, requested a review from andyleiserson. The last push was on 2026-11-21.
- **Approvals:** none
- **CI:** green (65 success, 2 neutral, 1 skipped). CI does not run the CTS, so the enabled CTS selector is checked only by the author's local run.
- **Summary:** Implements const evaluation of `Expression::Bitcast`. `expression_to_bytes` flattens a literal or `Compose` (through `flatten_compose`) to little-endian bytes, and `literal_from_bytes` builds the target scalars from them. This gives the WGSL layout for `vec2<f16>` <-> 32-bit and `vec4<f16>` <-> `vec2` of 32-bit casts. A size mismatch returns a new `InvalidBitcastArgs` error. A float result that is NaN or infinity is an error. Const bitcasts in function bodies are folded too. The PR moves `webgpu:shader,validation,expression,call,builtin,bitcast:*` from `cts_runner/fail.lst` to `cts_runner/test.lst`. Part of [#7700](https://github.com/gfx-rs/wgpu/issues/7700).
- **Findings:**
  1. [medium] `naga/src/proc/constant_evaluator.rs:2772-2805` A NaN or infinity result returns `ConstantEvaluatorError::TypeNotConstructible`, with the message "Type is not constructible". The behavior is correct per WGSL (a const expression that makes a NaN or infinity is a shader-creation error), but the message is wrong for this case. Users can see the change: `bitcast<f32>(0x7fc00000u)`, also inside a function body, now fails. There is no `wgsl_errors` test and no changelog entry. From code.
  2. andyleiserson's comments of 2026-11-20:
     - Use `flatten_compose`: done (`6d5722d10`).
     - Enable the related CTS tests: done (`bee1edb05`). The new `test.lst` line has a trailing space; `xtask/src/cts.rs:194` trims lines, so it is harmless.
     - A test that a const compose bitcast with mixed widths (for example `(u32, u16, u16)` to `vec4<u16>`) is rejected: not done. szymros answered that the front end rejects such a compose first, and asked whether to restrict the evaluator anyway.
     - Support only the bitcast overloads in the spec: not done. szymros asked whether he should; the code also accepts 64-bit and 16-bit integer sizes on purpose.
     - Put a type handle, not the expression, in the error: not done. szymros proposed a `resolve_type` approach and asked for a decision.
  3. [low] `naga/src/proc/constant_evaluator.rs:2826` `InvalidBitcastArgs { from: format!("{:?}", expr), ... }` formats the expression handle (for example `[12]`), and `to` is the `TypeInner` debug output. The error is built before it is needed. This is the open item in finding 2.
  4. [low] `naga/src/proc/constant_evaluator.rs:2719, 2762, 2817` `expression_to_bytes`, `literal_from_bytes` and `bitcast` are `pub` on the public `naga::proc::ConstantEvaluator`. This adds public API by accident. `literal_from_bytes` does not need `&mut self`.
  5. [low] `naga/tests/in/wgsl/bitcast-f16.wgsl` uses `let u = 4294967295;`. In WGSL this `let` is concretized to `i32`, so the value overflows and must be an error. Naga accepts it. Use `4294967295u`.
  6. [low] No changelog entry. PR template: the agent-disclosure lines are absent. "LLM Use?" says a Claude chatbot helped to understand the codebase and no code is AI-generated.
- **To land:** answer szymros's questions on the overloads and the error type; a dedicated error variant (or message) for NaN/infinity results, with a `wgsl_errors` test; a changelog entry; make the new methods private; fix `bitcast-f16.wgsl`. An agent or the author can do all of this after the answers.
- **Move-along action:** Ask andyleiserson to answer szymros's two questions (restrict to spec overloads? which type in the error?), then review.
- **Depth:** full for `constant_evaluator.rs` (both new commits and the bitcast functions at the head), the test inputs, and the CTS list change. I did not run the CTS selector. I skimmed the backend snapshots.

#### [#10961](https://github.com/gfx-rs/wgpu/issues/10961): Fix bitcasting packed vec3 struct field for MSL ([@IsseW](https://github.com/IsseW))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (author pushed after the last review contact). Last review contact: 2026-11-24, andyleiserson, review changes_requested.
- **Verdict:** Needs a bit of work (rebase, then a member approval)
- **Release:** effort low; importance normal; It is a 5-line MSL fix with a snapshot test that only needs a rebase and a re-review, and it fixes a Metal compile failure for a valid shader, which has a limited audience.
- **Waiting on:** maintainer (andyleiserson, re-review requested on 2026-11-27). The author addressed both of his comments. Then a rebase by the author.
- **Last activity:** 2026-11-27, IsseW, pushed the fixes, replied to the inline comment, and requested a review from andyleiserson.
- **Approvals:** none. andyleiserson requested changes on 2026-11-24 (GitHub `reviewDecision` is `CHANGES_REQUESTED`).
- **CI:** green. The "Format & Typos" job passes: `typos.toml` now lists `Isse` under "Usernames".
- **Summary:** In MSL, a `vec3` struct member that is followed by a scalar is emitted as `packed_float3`. `as_type<uint3>(s.v)` then has a 12-byte source and a 16-byte target, and Metal rejects it. The fix wraps the bitcast operand with `put_wrapped_expression_for_packed_vec3_access`, so the output is `as_type<metal::uint3>(metal::float3(s.v))`, as for swizzles and matrix multiplies. The test is one new line in `naga/tests/in/wgsl/globals.wgsl` (`test_msl_packed_vec3`), with updated snapshots for all backends.
- **Findings:**
  1. [low] andyleiserson's comments of 2026-11-24 are addressed: the user name is in `typos.toml`, and the test moved into `globals.wgsl` with the other packed vec3 tests. The SPIR-V snapshot diff (463 lines) is id renumbering only.
  2. [low] The PR description says the test is in `packed-vec3-bitcast.wgsl`. It is in `globals.wgsl`.
  3. [low] PR template: the agent-disclosure lines are absent. "LLM Use?" says an LLM made the minimal repro from the author's shader.
- **To land:** a rebase (`CHANGELOG.md` or snapshot conflicts); an approval from andyleiserson.
- **Move-along action:** Ask andyleiserson to re-review and approve, and ask IsseW to rebase.
- **Depth:** full

#### [#10990](https://github.com/gfx-rs/wgpu/issues/10990): [naga spv-out] Initialize workgroup arrays with distributed loops ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-20
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (no author action after the last review contact). Last review contact: 2026-11-20, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance low; A design decision (per-backend polyfill or a shared pass, [#10456](https://github.com/gfx-rs/wgpu/issues/10456)) blocks it and the code needs a CI test, and it helps devices without the zero-init extension (for example Adreno 5xx).
- **Waiting on:** maintainer decision: inner-daemons asks to hold this PR until a shared naga zero-initialization pass ([#10456](https://github.com/gfx-rs/wgpu/issues/10456), on top of [#10409](https://github.com/gfx-rs/wgpu/issues/10409)) is designed, so that each backend does not have its own copy of this logic. Then a member review. Maintainer policy decision on agent authorship. There was no comment after 2026-11-20.
- **Last activity:** 2026-11-20, inner-daemons (COLLABORATOR), comment: does not want per-backend zero-init logic (also raised on [#10314](https://github.com/gfx-rs/wgpu/issues/10314)); asks to stop work on this PR until the shared pass is decided; plans to work on it "in the next week or so". The last author commit is from 2026-11-19.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** In `ZeroInitializeWorkgroupMemoryMode::Polyfill`, the SPIR-V backend zeroes each workgroup array element in a loop that starts at the local invocation index and steps by the workgroup invocation count. Nested arrays become one flat loop with `UDiv`/`UMod` index math; structs that contain arrays are walked member by member; invocation 0 stores the values without arrays. One workgroup barrier follows. This is the SPIR-V version of [#10314](https://github.com/gfx-rs/wgpu/issues/10314) (HLSL), part of [#4592](https://github.com/gfx-rs/wgpu/issues/4592). Motivation: on an Oculus Quest 1 (Adreno 540, Vulkan 1.1, no `VK_KHR_zero_initialize_workgroup_memory`), the old single `OpConstantNull` store of an `array<atomic<u32>, 3584>` took 328 s to compile; the author reports 0.06 s with this PR. Snapshot churn is most of the 36 files; the PR adds SPIR-V snapshots for `workgroup-init-compute.wgsl`.
- **Findings:**
  1. [medium] Design conflict, not a code bug: inner-daemons (collaborator) objects to per-backend zero-init loops and wants a shared IR pass ([#10456](https://github.com/gfx-rs/wgpu/issues/10456), [#10409](https://github.com/gfx-rs/wgpu/issues/10409)). The code here duplicates the HLSL logic from [#10314](https://github.com/gfx-rs/wgpu/issues/10314) in a different form (`naga/src/back/spv/writer.rs:35-91`, `:3083-3248`). A maintainer must decide: land now as a fix for Adreno 5xx and devices without the extension, or wait for the shared pass.
  2. [medium, from code] `naga/src/back/spv/writer.rs:3051-3248` The polyfill path has no runtime test on CI. On Vulkan, `Polyfill` is used only when the device has neither Vulkan 1.3 nor `VK_KHR_zero_initialize_workgroup_memory` (`wgpu-hal/src/vulkan/adapter.rs:2970-2977`), or for mesh and task shaders on AMD proprietary drivers (`POLYFILL_MESH_TASK_WORKGROUP_ZERO_INIT`, `wgpu-hal/src/vulkan/adapter.rs:2378-2379`). Lavapipe is Vulkan 1.3, so the GPU test `ZERO_INIT_WORKGROUP_MEMORY_PARALLEL` takes the native path. The new code is checked only by snapshots and `spirv-val`, and by the author's runs on the Quest. This is a trusted-translator path for untrusted shaders: a skipped element leaks old workgroup memory. A naga or hal test option that forces `Polyfill` on a CI Vulkan device and runs the existing self-checking shader would close this.
  3. [low] Generated code is correct, from code and from the `wgsl-workgroup-var-init.spvasm` snapshot. Loop header has `OpPhi` first and `OpLoopMerge` before the conditional branch; the barrier is after all loops and after the invocation-0 `if`, in uniform control flow. The stride is the product of `entry_point.workgroup_size`, the same value written to `LocalSize`, so every index in `[0, count)` is stored by exactly one invocation. Index math for `array<struct{array}>` paths is correct. Atomics are zeroed with `OpStore`, as on trunk.
  4. [low] `naga/src/back/spv/writer.rs:3051-3056`, `:3093-3102`, `:3229-3235` The overflow checks on invocation count and element count are good, but `flat_index + invocations` can wrap in 32 bits if `count + invocations > 2^32`, which gives a loop that does not end. wgpu-core limits workgroup storage and invocations before the backend runs (`wgpu-core/src/validation.rs:1867`), so `wgpu` cannot reach it. A direct naga user with extreme sizes can.
  5. [low] The mesh and task snapshots change (`wgsl-mesh-shader*.spvasm`, `wgsl-primitive-index-mesh-shader`). With the AMD workaround above, AMD proprietary drivers get the new loops in mesh and task shaders. The description does not mention this, and it is not tested on AMD.
  6. [low] `CHANGELOG.md:418` The entry has a typo ("Xiammi") and claims "Oculus Quest 1, Xiammi, and HTC phones" and a "Qualcomm shader compiler bug". The PR shows measurements only on the Quest 1. The entry should say what was measured. Trunk is moving to changelog fragments, so the changelog entry will need to move.
  7. [low] The "WebGPU implementations may be affected" box is not checked, but Firefox on Vulkan devices without the extension (Android, older drivers) uses this path.
  8. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked. The "description was automatically written by an Agent" line is `- []`, which does not render as a checkbox, but "LLM Use?" says Claude Code (Opus 5.5) found the problem, wrote the code, ran the tests and drafted the description and commit message. "I self-reviewed and fully understand this PR" is checked. Same pattern as [#10979](https://github.com/gfx-rs/wgpu/issues/10979).
- **To land:** maintainer decides between this PR and the shared pass ([#10456](https://github.com/gfx-rs/wgpu/issues/10456)); if this PR goes ahead: a test that forces the polyfill on CI, fix the changelog entry, a member review. Not likely before the release, because of the open design objection.
- **Move-along action:** decide with inner-daemons if a per-backend SPIR-V polyfill can land as a fix for devices without the extension, or if it waits for [#10456](https://github.com/gfx-rs/wgpu/issues/10456).
- **Depth:** full (2026-11-20; snapshot outputs checked by sample: `wgsl-workgroup-var-init`; the other snapshot files were not read line by line). Not re-reviewed on 2026-11-30 (no new code).

#### [#11034](https://github.com/gfx-rs/wgpu/issues/11034): [naga spv-out] Emit explicit layout decorations only on buffer types ([@hem4arya](https://github.com/hem4arya))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; The diff is small and clean, but the maintainer must first choose it over [#9295](https://github.com/gfx-rs/wgpu/issues/9295), [#11132](https://github.com/gfx-rs/wgpu/issues/11132) and the draft [#11173](https://github.com/gfx-rs/wgpu/issues/11173), and the bug ([#7696](https://github.com/gfx-rs/wgpu/issues/7696)) is old, not a v31 regression, and wgpu-hal hides its validation message.
- **Waiting on:** maintainer (jimblandy is assigned). No maintainer reply yet.
- **Last activity:** 2026-11-20, hem4arya, opened the PR (single commit). The PR was updated on 2026-11-25 with no comment (probably the assignment).
- **Approvals:** none
- **CI:** green
- **Summary:** Before it writes types, the SPIR-V writer collects the types that are reachable from globals in buffer address spaces, and from the pointee of buffer pointer types. Only these types get `ArrayStride`, `Offset`, `MatrixStride` and `ColMajor`. The std140 compat structs and the runtime-array wrapper always get them. This removes VUID-StandaloneSpirv-None-10684 errors for function, private and workgroup composites that no buffer uses. The PR says that a type that a buffer and a local both use keeps its decorations and is still invalid; that case needs a second type and a conversion.
- **Findings:**
  1. [low] `naga/src/back/spv/writer.rs:4179` The list of address spaces with no layout is `Function | Private | WorkGroup | Handle`. `TaskPayload`, `RayPayload` and `IncomingRayPayload` keep the decorations. The snapshot `wgsl-mesh-shader.spvasm` shows that the task payload struct `%6` keeps its `Offset`s. [#9295](https://github.com/gfx-rs/wgpu/issues/9295) and [#11173](https://github.com/gfx-rs/wgpu/issues/11173) remove them for task payloads. If this PR adds these three spaces, it also covers all of [#11132](https://github.com/gfx-rs/wgpu/issues/11132) (a type with a `bool` cannot be in a buffer).
  2. [low] No test covers a type that is in both a buffer and a local. The PR says this case is out of scope. A snapshot that shows the decorated shared type would record the known gap.
  3. [low] Agent disclosure: Claude wrote the code, the test, the changelog and the description, at the author's direction. "Created by an Agent" is not checked. The author says that he reviewed the change.
  - Checked: the set is a visited-set walk, so its cost is linear in the type arena. The set is computed in `write_logical_layout` before the type loop, and no arena type is written before that point. Uniform types keep their decorations and the std140 compat struct keeps its own (sampled in the new `wgsl-7696-explicit-layout.spvasm`). The 67 changed snapshots only remove decoration lines (sampled `access`, `mesh-shader`, `ray-query`).
- **To land:** Rebase (CHANGELOG and snapshots conflict). Optionally add `TaskPayload`, `RayPayload` and `IncomingRayPayload` to the no-layout list and regenerate snapshots. Maintainer review.
- **Move-along action:** Decide that this PR is the first step for [#7696](https://github.com/gfx-rs/wgpu/issues/7696) (see the note below), and ask hem4arya to rebase and add the payload address spaces.
- **Depth:** full for `naga/src/back/spv/{mod.rs,writer.rs}`, the test and CHANGELOG; snapshots sampled.
- **Relation to [#9295](https://github.com/gfx-rs/wgpu/issues/9295), [#11132](https://github.com/gfx-rs/wgpu/issues/11132) and [#11173](https://github.com/gfx-rs/wgpu/issues/11173):** All four PRs change which SPIR-V types get explicit layout decorations, and all edit `write_type_declaration_arena` and `decorate_struct_member` in `writer.rs`, so they conflict textually.
  - [#11034](https://github.com/gfx-rs/wgpu/issues/11034) (this PR, about 80 lines): no layout on types that no buffer reaches. It fixes the common case in all SPIR-V versions and adds no instructions.
  - [#11132](https://github.com/gfx-rs/wgpu/issues/11132) (about 60 lines): no layout on types that contain a `bool`. Because such types can never be in a buffer, [#11034](https://github.com/gfx-rs/wgpu/issues/11034) removes the same decorations, except on task payload and ray payload types. With finding 1 applied, [#11132](https://github.com/gfx-rs/wgpu/issues/11132) is redundant.
  - [#9295](https://github.com/gfx-rs/wgpu/issues/9295) (kvark, "Needs a lot of work"): undecorated copies plus `OpCopyLogical` for types that buffers and workgroup variables share, on SPIR-V 1.4+, workgroup and task payload only. It has two confirmed bugs.
  - [#11173](https://github.com/gfx-rs/wgpu/issues/11173) (a1x-an, draft): about 2,800 lines of production code in spv-out and spv-in (type split, three conversion strategies, `OpCopyLogical` import) and removal of the 10684 suppression in wgpu-hal. It says that it supersedes [#9295](https://github.com/gfx-rs/wgpu/issues/9295), [#10928](https://github.com/gfx-rs/wgpu/issues/10928) and [#11034](https://github.com/gfx-rs/wgpu/issues/11034). It is too large to review as one PR.
  - Recommendation: land [#11034](https://github.com/gfx-rs/wgpu/issues/11034) first. Close [#11132](https://github.com/gfx-rs/wgpu/issues/11132) after [#11034](https://github.com/gfx-rs/wgpu/issues/11034) covers task payloads, or land [#11132](https://github.com/gfx-rs/wgpu/issues/11132) only if [#11034](https://github.com/gfx-rs/wgpu/issues/11034) stalls. The shared-type case (buffer type copied into a local) is the only part left after that. Solve it on top of [#11034](https://github.com/gfx-rs/wgpu/issues/11034), either with [#9295](https://github.com/gfx-rs/wgpu/issues/9295)'s approach (rebased, bugs fixed) or with a small slice of [#11173](https://github.com/gfx-rs/wgpu/issues/11173). Do not remove the wgpu-hal suppression until the shared-type case is fixed.

#### [#11040](https://github.com/gfx-rs/wgpu/issues/11040): fix(naga hlsl-out): Don't generate duplicate image query functions ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; The diff is small and correct for the access-mode case, but a second duplicate case with the same cause stays, and the bug makes DX12 shader compilation fail for valid WGSL.
- **Waiting on:** a maintainer, for a first review.
- **Last activity:** 2026-11-21, andyleiserson opened the PR.
- **Approvals:** none
- **CI:** green.
- **Summary:** Fixes [#4486](https://github.com/gfx-rs/wgpu/issues/4486). The HLSL writer keys wrapped image query functions by `ImageClass`, which includes the storage access mode. Two storage textures that differ only in access mode got two functions with the same name and signature, and DXC rejects the redefinition. The PR adds `WrappedImageQuery::new`, which sets the access mode to `LOAD` before the key is made. A snapshot test covers the case from the issue. The author wrote the PR without an LLM.
- **Findings:**
  1. [medium] `naga/src/back/hlsl/help.rs:59` (from code) The same bug stays for storage formats. The key keeps `format`, but `write_image_type` writes `format.to_hlsl_str()`, and many formats map to one HLSL type (`naga/src/back/hlsl/conv.rs:131`). For example, `rgba8uint` and `rgba32uint` both give `RWTexture2D<uint4>`, so `textureDimensions` on one texture of each format writes `NagaRWDimensions2D(RWTexture2D<uint4>)` two times. Both formats are core WebGPU storage formats. The new doc comment on `WrappedImageQuery` says that fields that do not change the signature must be normalized, so the format is a direct case for the same fix (for example, key by the HLSL type string, or normalize `format` to one representative format per HLSL type).
  2. [low] `naga/src/back/hlsl/conv.rs:145` Not in this PR: `Rg32Uint` maps to `int4` and `Rg32Sint` maps to `uint4`. The signs look swapped. This is a separate trunk bug that this review found.
- **To land:** Normalize the storage format too, or say why not; add a case to the snapshot test; rebase for the CHANGELOG conflict.
- **Move-along action:** Review, and ask the author to extend the normalization to storage formats that share an HLSL type.
- **Depth:** full

#### [#11042](https://github.com/gfx-rs/wgpu/issues/11042): Msl const explicit padding ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; It fixes a Metal compile error for common constant structs (part of [#4348](https://github.com/gfx-rs/wgpu/issues/4348)), but the fix causes an output size problem on untrusted input that needs a design change.
- **Waiting on:** a maintainer, for a first review.
- **Last activity:** 2026-11-21, inner-daemons took the PR out of draft.
- **Approvals:** none
- **CI:** green.
- **Summary:** Part of [#4348](https://github.com/gfx-rs/wgpu/issues/4348). In a `constant` struct initializer, the MSL writer wrote `{}` for each `char _padN[size]` padding member. Metal then fails with "cannot have global constructors" when the struct also has a matrix or `packed_float3` member. The PR records the size of each padding member (also trailing padding), and writes it as `{0, 0, ...}` with one zero for each byte. The LLM section says that an LLM wrote the code and the author verified the issue and the fix. The agent-disclosure boxes are not filled in.
- **Findings:**
  1. [high] `naga/src/back/msl/writer.rs:2100` (from code) Output size grows linearly with the padding size, not with the shader size. A struct member with `@size(N)` or `@align(N)` makes padding of up to `MAX_TYPE_SIZE` (`i32::MAX`) bytes, and `put_padding_zeros` writes 3 bytes of text for each padding byte. A short WGSL shader can thus make naga allocate gigabytes of MSL text and abort on OOM. Firefox passes untrusted WGSL to this writer. Before the PR, the declaration `char _padN[N]` and the `{}` initializer were constant size.
  2. [medium] `naga/src/back/msl/writer.rs:2191` (from code) The change applies to all `Compose` expressions, also function-scope ones, because `put_possibly_const_expression` serves both. The snapshots show this: `wgsl-quad.metal`, `wgsl-interface.metal`, the early-depth-test outputs and others now get zero lists in local temporaries, where `{}` was correct. If the explicit zeros stay, limit them to module-scope `constant` initializers, and find a bounded form for large padding (for example, a cap with an error, or a different padding representation).
  3. [low] `naga/src/back/msl/writer.rs:8580` The entry point argument path still writes `{}` for padding and writes no trailing padding. This is consistent with the function-scope case, but the two paths now differ.
- **To land:** Bound the output size for large padding; limit the explicit zeros to `constant` initializers; rebase for the CHANGELOG conflict.
- **Move-along action:** Ask the author to bound the padding output and limit it to `constant` initializers.
- **Depth:** full (snapshots sampled: the new `4348-const-struct-padding` outputs and the changed MSL lines)

#### [#11043](https://github.com/gfx-rs/wgpu/issues/11043): Msl inline matrix const refs ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort medium; importance low; The diff is 10 lines and the bug occurs only for SPIR-V input on Metal.
- **Waiting on:** a maintainer, for a first review.
- **Last activity:** 2026-11-21, inner-daemons pushed the last commit and took the PR out of draft.
- **Approvals:** none
- **CI:** green.
- **Summary:** Part of [#4348](https://github.com/gfx-rs/wgpu/issues/4348). A named constant whose initializer refers to a different named constant (the SPIR-V frontend makes these) gives `constant T A = B;` in MSL. Metal rejects this with "cannot have global constructors" when the type has class-type members. The PR makes `put_const_expression` replace each `Expression::Constant` with the initializer of that constant, recursively. A SPIR-V snapshot test covers matrices, arrays of matrices and structs with `packed_float3`. The LLM section says that an LLM wrote the code and the author verified it. The agent-disclosure boxes are not filled in.
- **Findings:**
  1. [low] `naga/src/back/msl/writer.rs:2005` The comment says the inlining is for constants "with class-type members", but the code inlines every constant reference. The last commit made this change on purpose; the comment is out of date.
  2. [low] `naga/src/back/msl/writer.rs:2008` The inlining expands the constant graph into a tree, so a chain of SPIR-V constants that each refer to the one before two times gives output that grows exponentially with the chain length. WGSL constants get the same expansion on trunk already, because the constant evaluator gives back the shared initializer handle (`naga/src/proc/constant_evaluator.rs:1135`). Thus the PR does not add a new kind of problem. A different design is to do the same "see through" step in the SPIR-V frontend, which the constant evaluator comment says is the intent ("avoid having constants pointing to other constants"). That would fix all backends.
- **To land:** Rebase for the CHANGELOG conflict. Optional: fix the comment.
- **Move-along action:** Decide if the fix belongs in the MSL backend or in the SPIR-V frontend; if the backend is acceptable, approve after the rebase.
- **Depth:** full

#### [#11044](https://github.com/gfx-rs/wgpu/issues/11044): fix(naga): limit inlined function size in validator ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance high; The diff is small and written by a maintainer, and it stops a short untrusted shader from making an exponentially large program for drivers that inline all calls ([#10900](https://github.com/gfx-rs/wgpu/issues/10900)).
- **Waiting on:** a maintainer review. No reviewer is assigned or requested.
- **Last activity:** 2026-11-21, inner-daemons pushed a commit that explains why call statements are counted.
- **Approvals:** none. A member approval is necessary.
- **CI:** green.
- **Summary:** The analyzer computes `inlined_size` for each function: its expression count, plus one for each statement, plus the `inlined_size` of each callee. The validator rejects a function whose size is more than `MAX_INLINED_FUNCTION_SIZE` (128Mi) with the new `FunctionError::InlinedSizeLimitExceeded`. The count is linear in the module size and uses saturating adds, so a 64-level doubling chain cannot overflow. Closes [#10900](https://github.com/gfx-rs/wgpu/issues/10900); the author says that the naga inline pass ([#10355](https://github.com/gfx-rs/wgpu/issues/10355)) needs it.
- **Findings:**
  1. [medium] `naga/src/valid/mod.rs:49` The limit is high for the stated goal (from code). Each doubling level adds one function, so a shader with 26 levels (about 64Mi statements) passes and can still stall DXC or a driver. The check stops unbounded growth, but not stalls. This is a decision for the maintainer: keep 128Mi, or use a lower value such as 1Mi to 16Mi. The description says the value can change later.
  2. [low] `naga/src/valid/analyzer.rs:310` `inlined_size` is a new `pub` field on `FunctionInfo`. Most similar data on this struct is public, so this agrees with the existing style, but it adds public API that `wgpu` users can read.
  3. [low] Loop unrolling is not counted. The description says this.
- **To land:** a member approval; a decision on the limit value.
- **Move-along action:** Decide the limit value, then approve.
- **Depth:** full

#### [#11045](https://github.com/gfx-rs/wgpu/issues/11045): Make GLSL writer API match other backend APIs more closely ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort medium; importance low; It is a mechanical API refactor with no behavior change, but it breaks the naga GLSL API, so it is better to land it in v31 together with the other breaking changes, or to wait for the next major release.
- **Waiting on:** a maintainer, for a first review and the API decision.
- **Last activity:** 2026-11-22, inner-daemons took the PR out of draft (the author's own empty review is from 2026-11-21).
- **Approvals:** none
- **CI:** green.
- **Summary:** The GLSL `Writer` took the module in `new` and could fail there; other backends take the module in `write`. The PR splits the writer: the public `Writer` holds the output, options, pipeline options and policies, and `Writer::write(module, info)` makes a private `ModuleWriter` for one module and entry point. `new` is infallible and `const`; `finish` gives back the output. Callers in wgpu-hal GLES, naga-cli, benches, tests and the crate docs are updated. The PR is needed by the draft [#10409](https://github.com/gfx-rs/wgpu/issues/10409) (IR transformation pass infrastructure). An LLM wrote the code; the author reviewed it.
- **Findings:**
  1. [low] `naga/src/back/glsl/writer.rs:31` The error list in the doc of `write` keeps the old text "If the version specified is invalid or supported" (the word "not" is missing).
- **To land:** Maintainer decision on the API break for v31.
- **Move-along action:** Decide if this API break goes into v31; if yes, approve.
- **Depth:** full

#### [#11047](https://github.com/gfx-rs/wgpu/issues/11047): fix(naga): const-evaluate casts from f64, i64 and u64 ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance normal; The diff is small and mechanical with good tests, and it fixes valid native shaders (`f64`/`i64`/`u64` const casts) that naga rejects.
- **Waiting on:** maintainer review; the author must rebase.
- **Last activity:** 2026-11-21, inner-daemons, opened the PR and pushed the changelog link.
- **Approvals:** none
- **CI:** green. The conflict is only in `CHANGELOG.md`.
- **Summary:** The constant evaluator rejected conversions from `f64`, `i64` and `u64` to the other scalar types, and from `i64`/`u64` to `f64`. Runtime code accepts the same conversions. The PR fills in the missing match arms in `naga/src/proc/constant_evaluator.rs`: integer to integer truncates with `as`, `f64` to integer clamps with the existing `IntFloatLimits` table, and to `bool` compares with zero. Closes [#10931](https://github.com/gfx-rs/wgpu/issues/10931). The LLM Use section says an LLM wrote the code and the author reviewed every line; the agent boxes are not filled.
- **Findings:**
  1. [low] `naga/src/proc/constant_evaluator.rs` (F32 arm): `f64` to `f32` uses `v as f32`. A value far out of range becomes infinity, and the later literal check reports "Float literal is infinite", which is a shader-creation error but names the wrong cause. A value a little above `f32::MAX` rounds down to `f32::MAX` and is accepted, but the WGSL spec (#floating-point-conversion) makes any value outside the finite range a shader-creation error in a const-expression. [#11124](https://github.com/gfx-rs/wgpu/issues/11124) adds `f16_from_finite` for the same rule; one helper could cover both.
  2. [low] `CHANGELOG.md` conflicts with trunk.
- **To land:** rebase; member review.
- **Move-along action:** review and ask for a rebase. Land it in either order with [#11124](https://github.com/gfx-rs/wgpu/issues/11124) (only `CHANGELOG.md` conflicts between them).
- **Depth:** full. I checked the clamp limits against `naga/src/proc/type_methods.rs` and the spec float-to-integer algorithm; the test expectations (for example `i32(1e20lf) == 2147483647i`) agree with both.

#### [#11048](https://github.com/gfx-rs/wgpu/issues/11048): Clean up naga WGSL enable extensions file ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 8 days, since 2026-11-22 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort medium; importance low; A 1100-line refactor needs a real review and a landing-order decision with [#11155](https://github.com/gfx-rs/wgpu/issues/11155), and the only behavior fix is in WGSL backend output for ray queries.
- **Waiting on:** maintainer review.
- **Last activity:** 2026-11-22, inner-daemons, last update (no comments or reviews).
- **Approvals:** none
- **CI:** green
- **Summary:** Replaces the three enums and the struct of bools in `front/wgsl/parse/directive/enable_extension.rs` with one `bitflags` set, `EnableExtensions`, in `naga/src/common/wgsl/enable_extension.rs`, declared by a macro table (name, WGSL identifier, capabilities). The WGSL front end and the WGSL backend both use it. The backend now writes `enable wgpu_ray_query;` and `enable wgpu_ray_query_vertex_return;` when needed, and no longer writes `enable wgpu_ray_tracing_pipeline;` for every `acceleration_structure`. Closes [#10128](https://github.com/gfx-rs/wgpu/issues/10128). The LLM Use section says an LLM wrote the code from the author's design and the author reviewed every line.
- **Findings:**
  1. [medium] Public API removal: `naga::front::wgsl::{EnableExtension, ImplementedEnableExtension, UnimplementedEnableExtension}` are gone. The changelog has an entry under breaking changes. Trunk's `CHANGELOG.md` says ErichDonGubler exposed `UnimplementedEnableExtension` in [#8237](https://github.com/gfx-rs/wgpu/issues/8237), probably for Firefox. I did not check Firefox's code. Ask Erich before landing.
  2. [medium] Conflicts with [#11155](https://github.com/gfx-rs/wgpu/issues/11155) in five files, including a modify/delete conflict on `naga/src/front/wgsl/parse/directive/enable_extension.rs`. After this PR, [#11155](https://github.com/gfx-rs/wgpu/issues/11155)'s extension becomes one table line plus the front-end checks.
  3. [low] The PR body says "Testing: None", but the PR adds two WGSL snapshot tests for the ray-query fix and a unit test that every table entry round-trips.
- **To land:** confirm that Firefox does not use the removed types; decide the order with [#11155](https://github.com/gfx-rs/wgpu/issues/11155); member review.
- **Move-along action:** ask ErichDonGubler about [#8237](https://github.com/gfx-rs/wgpu/issues/8237)'s use of `UnimplementedEnableExtension`, then review.
- **Depth:** full for `naga/src`. I compared each capability in the new table with the old `capability()` match (identical, including `ACCELERATION_STRUCTURE_BINDING_ARRAY`), and the `enable` output order with the old writer (identical apart from the new ray-query lines). The dropped `per_primitive` arm in the writer is covered by `Module::uses_mesh_shaders`.

#### [#11073](https://github.com/gfx-rs/wgpu/issues/11073): HLSL/MSL: fix some mesh/task shader inputs used incorrectly with nested functions ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-22.
- **Waiting:** 8 days, since 2026-11-22 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort medium; importance low; The code fix is small but touches the entry point wrapper logic of two backends, and mesh shaders are an experimental feature.
- **Waiting on:** a maintainer, for a first review.
- **Last activity:** 2026-11-22, inner-daemons took the PR out of draft.
- **Approvals:** none
- **CI:** green.
- **Summary:** HLSL and MSL wrap task and mesh entry points in an outer function. When the inputs come in a struct, three bugs occur. HLSL: `write_ep_arguments_initialization` took the input struct out of `entry_point_io` and did not put it back, so the outer wrapper called the inner function with an undeclared struct variable; the PR puts it back. HLSL: the wrapper always added a second `SV_GroupIndex` parameter; the PR uses `input.<member>` when the input struct has one, and a new `extra_local_invocation_index` flag controls the extra parameter. MSL: the wrapper used the struct member name instead of the flattened argument name; the PR stores the generated name. An LLM found the bugs and wrote the fix and part of the description. The checkbox "I self-reviewed and fully understand this PR" is not checked, but the LLM section says the author reviewed every line.
- **Findings:**
  1. [low] `naga/src/back/hlsl/writer.rs:1833` and `naga/src/back/msl/writer.rs:7895` The fixes also change non-nested compute entry points that have a struct input with `local_invocation_index` and need workgroup initialization. The generated code is better for these too, but the CHANGELOG entry names only task and mesh shaders, and no snapshot covers the compute case.
- **To land:** Author confirms the self-review checkbox; maintainer review.
- **Move-along action:** Ask the author to check the self-review box, then review.
- **Depth:** full (snapshots sampled: the HLSL and MSL outputs of the new test. In the HLSL output, the wrapper passes the input struct to the inner function and has one `SV_GroupIndex`; the MSL output uses `index_1` and `index_2` in the struct rebuild.)

#### [#11081](https://github.com/gfx-rs/wgpu/issues/11081): naga: enforce callee ordering on Statement::Call during handle validation ([@a1x-an](https://github.com/a1x-an))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 8 days, since 2026-11-22 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance high; A three-line validator fix stops a panic in the analyzer that a forward or recursive `void` call causes, and glsl-in on trunk makes such calls from valid and from recursive GLSL.
- **Waiting on:** inner-daemons (assigned and requested) for a review.
- **Last activity:** 2026-11-29, inner-daemons commented that the PR can be relevant for [#10409](https://github.com/gfx-rs/wgpu/issues/10409) (draft: naga IR transformation pass infrastructure).
- **Approvals:** none. A member approval is necessary.
- **CI:** green.
- **Summary:** `validate_module_handles` checks `callee < caller` for `Expression::CallResult`, but not for `Statement::Call`. A forward or self call with no result passes handle validation, and `FunctionInfo::process_block` then panics on `other_functions[function.index()]` (`naga/src/valid/analyzer.rs:1112` on trunk), because `other_functions` holds only the functions before the caller. The PR gives the current function handle to `validate_block_handles` and calls `check_dep` on `Statement::Call`. I checked the trunk code: the panic path is real, and each module that the new check rejects panicked before, so no valid module changes behavior.
- **Findings:**
  1. [low] `naga/src/valid/handles.rs:1268` and `naga/tests/naga/validation.rs:2207` The unit test and the integration test overlap; the integration test alone proves the fix. This is acceptable as is.
- **To land:** a member approval.
- **Move-along action:** Approve and queue. It does not depend on [#11088](https://github.com/gfx-rs/wgpu/issues/11088).
- **Depth:** full

#### [#11088](https://github.com/gfx-rs/wgpu/issues/11088): [naga/glsl-in] Topologically sort `Module::functions` and reject static recursion ([@a1x-an](https://github.com/a1x-an))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-23.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; About 180 lines of new reorder logic in glsl-in need a real review, and the fix is for GLSL users only ([#11081](https://github.com/gfx-rs/wgpu/issues/11081) already removes the panic).
- **Waiting on:** inner-daemons (requested) for a review; the author for a rebase.
- **Last activity:** 2026-11-29, inner-daemons was requested as reviewer. No comments.
- **Approvals:** none. A member approval is necessary.
- **CI:** green.
- **Summary:** In glsl-in, a prototype reserves a handle in `module.functions` in source order, so valid GLSL such as `void caller(); void callee() {} void caller() { callee(); }` makes a caller with a lower handle than its callee. The validator then reports `ForwardDependency`, or panics for a `void` call on trunk. The PR records each call edge before `Block::cull`, and after `add_entry_point` it runs `reorder_functions`: a fast check, then an iterative three-color DFS that rejects static recursion with a GLSL semantic error at the call site, or reorders the arena and remaps `Handle<Function>` in all functions and entry points.
- **Findings:**
  1. [low] `CHANGELOG.md` The conflict with trunk is only in `CHANGELOG.md` (checked with `git merge-tree`). A rebase is necessary.
  2. [low] `naga/src/front/glsl/functions.rs:1740` `remap_function_calls` matches all `Statement` variants with no wildcard. I compared it with the trunk `Statement` enum and all 26 variants are present. A new variant will cause a compile error here, which is the correct behavior.
  3. [low] `naga/src/front/glsl/functions.rs:1408` The DFS is iterative and linear in functions plus calls, so a deep call chain in an untrusted shader cannot overflow the stack. Each `module.functions.append` in glsl-in has a matching `function_calls.insert`, so the `HandleVec::insert` order assert holds. spv-in does a similar reorder with `petgraph`; the PR does not add `petgraph` to glsl-in. This is acceptable.
- **To land:** a rebase for `CHANGELOG.md`; a member review and approval.
- **Move-along action:** Review after [#11081](https://github.com/gfx-rs/wgpu/issues/11081) or with it; they touch different files and can land in either order.
- **Depth:** full

#### [#11090](https://github.com/gfx-rs/wgpu/issues/11090): Address the first instance offset being misused ([@MikeGrier](https://github.com/MikeGrier))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-25.
- **Waiting:** 7 days, since 2026-11-23 (no author action after the last review contact). Last review contact: 2026-11-23, inner-daemons, review approved.
- **Verdict:** Land as is
- **Release:** effort low; importance high; The change is about 90 lines in one file with good snapshots, and it fixes wrong rendering that users hit on DX12 (all Bevy 0.20 sprites, on Intel and NVIDIA).
- **Waiting on:** maintainer, for a member approval.
- **Last activity:** 2026-11-25, GrayM8 (not a member), commented that the bug breaks every Bevy 0.20 `Sprite` on DX12 with naga 30.0.1, and that at this PR's head the offset is added once.
- **Approvals:** inner-daemons (COLLABORATOR, 2026-11-23, after the last commit). The review decision is `REVIEW_REQUIRED`, so a member approval is necessary. Copilot also commented.
- **CI:** green.
- **Summary:** Fixes [#4564](https://github.com/gfx-rs/wgpu/issues/4564). On DX12, the HLSL back end added `first_vertex` or `first_instance` from the special constants at each use of `vertex_index` or `instance_index`. A copy into a `let` added it twice (once in the named expression, once at each use of the name), and a struct passed to a function never got it. The PR adds the offset once, where the entry point initializes its arguments: a vertex entry point with these built-ins now always uses the flattened input struct (`has_offset_builtin`), and `write_ep_argument_initialization` adds the offset. The per-use code is removed; the `NumWorkGroups` case stays. Adds a snapshot test for the three cases; three other HLSL snapshots change.
- **Findings:**
  1. [low] Each vertex entry point that reads `vertex_index` or `instance_index` now takes a single input struct, so its HLSL signature changes (see `wgsl-interface.hlsl`, `wgsl-skybox.hlsl`). Input semantics match by name, so the input layout does not change. The existing `vertex_indices` GPU test passes on the Windows CI jobs, which covers plain parameters with base vertex and base instance.
  2. [low] No GPU test covers the `let` copy or the struct-to-function case. The snapshot test shows the fix; a GPU case in `vertex_indices` would guard against a regression.
  3. [low] The checklist uses `[~]` for "I self-reviewed and fully understand this PR" and for the changelog box. The author says that LLMs wrote the code and that he cannot fully explain the problem space. The agent-disclosure boxes are not present. The `CHANGELOG.md` entry is present, under Bug Fixes / naga.
- **To land:** member approval.
- **Move-along action:** Approve and queue; it is a high-impact DX12 fix with a collaborator approval and a third-party confirmation.
- **Depth:** full

#### [#11091](https://github.com/gfx-rs/wgpu/issues/11091): fix: return a SPIR-V writer error for unsupported pointer arguments ([@mvanhorn](https://github.com/mvanhorn))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (no author action after the last review contact). Last review contact: 2026-11-29, inner-daemons, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance high; Untrusted WGSL such as `take(&s.a)` passes validation and panics the SPIR-V writer ([#4540](https://github.com/gfx-rs/wgpu/issues/4540)), but the agreed fix is a rework that moves the rule into the validator ([#6875](https://github.com/gfx-rs/wgpu/issues/6875)).
- **Waiting on:** the author, for the rework that inner-daemons accepted on 2026-11-29.
- **Last activity:** 2026-11-29, inner-daemons told the author to move the check into the validator; the author offered to do this.
- **Approvals:** none.
- **CI:** green.
- **Summary:** The SPIR-V writer reads `self.cached[argument]` for each call argument. A pointer made by `Access` or `AccessIndex` (for example `&s.a` or `&s.b[i]`) is not cached, so the writer panics. The PR returns `Error::FeatureNotImplemented` for such arguments in `naga/src/back/spv/block.rs`. inner-daemons asked for the check in the validator: without the `unrestricted_pointer_parameters` extension ([#5158](https://github.com/gfx-rs/wgpu/issues/5158)), WGSL requires that a pointer argument has the same memory view as its root identifier.
- **Findings:**
  1. [high] `naga/src/back/spv/block.rs:3979` The current code only hides the problem in one backend (from code). The PR test confirms that the validator accepts `take(&s.a)`, so other backends get IR that WGSL does not allow. The validator rule ([#6875](https://github.com/gfx-rs/wgpu/issues/6875)) is the correct fix, and the author agreed to do it.
  2. [low] No `CHANGELOG.md` entry. The rework needs one, because it changes which WGSL shaders validate.
  3. [low] Agent disclosure: the agent boxes of the template are missing; the body says only "AI was used for assistance." The Testing section reads like generated text ("hosted CI not run", "no test runner for it was available"), and the author comment of 2026-11-29 ends with a hidden marker `<!-- r:d9e734ad0d5e.adb67715b332 -->`. This suggests a tool wrote or posted parts of the PR. The maintainer can ask the author to fill in the disclosure boxes.
- **To land:** a rework that moves the rule into `naga/src/valid/function.rs` with a validation test; a changelog entry; a member review.
- **Move-along action:** Wait for the rework; ask for the agent-disclosure boxes at the same time.
- **Depth:** full

#### [#11104](https://github.com/gfx-rs/wgpu/issues/11104): [naga/spv-out] Emit FPRoundingMode RTE on direct f16 storage stores ([@a1x-an](https://github.com/a1x-an))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, inner-daemons, comment.
- **Verdict:** Close
- **Release:** effort medium; importance low; It needs a design decision on behavior that WGSL does not require, and a collaborator recommends to close it.
- **Waiting on:** maintainer. inner-daemons said on 2026-11-29 and 2026-11-30 that he would close it. On 2026-11-30 the author asked to choose: keep it as is, put it behind a `WriterFlags` flag, or close it.
- **Last activity:** 2026-11-30, inner-daemons, comment ("If it were up to me I'd probably close it").
- **Approvals:** none (review requested from inner-daemons)
- **CI:** green
- **Summary:** For a `Store` into a storage buffer whose value is an `As` to `f16` from `f32` or `f64`, with `ref_count == 1`, the SPIR-V writer adds `FPRoundingMode RTE` to the `OpFConvert`. This makes direct narrowing stores round to nearest even on Vulkan drivers that default to round toward zero (the author measured NVIDIA). It adds a 581-line rspirv test, a snapshot and a Vulkan-only GPU test.
- **Findings:**
  1. [medium, from code] `naga/src/back/spv/block.rs:320` The decoration applies only when the conversion has one use and goes directly to a storage `Store`. `let h = f16(x); a[0] = h; b[0] = h;`, `vec2<f16>(f16(a), f16(b))`, workgroup stores and stage outputs keep the driver default. Thus one shader can round the same conversion two ways. WGSL lets the implementation choose either neighbor, and the HLSL and MSL rules differ (see the thread). This is the design question to decide.
  2. [low] `naga/src/back/spv/block.rs:334` The `is_atomic_pointer` check cannot be true, because the validator rejects `atomic<f16>`. The author agrees.
  3. [low] `naga/tests/naga/f16_store_rounding.rs` (581 lines) repeats much of the snapshot and tests unrelated casts. The 30-line doc comment on `is_f16_narrowing_storage_store` is longer than the repository code style allows. The author offered to trim both.
  4. [low] Agent disclosure: the PR template agent boxes are missing. The "LLM Use" section says that an LLM helped with the patch, the tests and the description.
- **To land:** A maintainer decision first. If it stays: put it behind an opt-in option, remove the atomic check, trim the test and the comment.
- **Move-along action:** Reply with the decision. The recommendation is to close, in agreement with inner-daemons.
- **Depth:** full for `block.rs`, the GPU test and CHANGELOG; the rspirv test skimmed.

#### [#11108](https://github.com/gfx-rs/wgpu/issues/11108): [naga wgsl-in] Report the texture_and_sampler_let language extension ([@apollo-2006](https://github.com/apollo-2006))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-24.
- **Waiting:** 6 days, since 2026-11-24 (no author action after the last review contact). Last review contact: 2026-11-24, sagudev, review approved.
- **Verdict:** Land as is
- **Release:** effort low; importance normal; A 20-line diff that makes wgpu advertise a WGSL language feature it already supports, which fixes WebGPU CTS cases and was requested for Firefox.
- **Waiting on:** member approval.
- **Last activity:** 2026-11-24, sagudev, approved with one inline comment.
- **Approvals:** sagudev (COLLABORATOR). The review decision is `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green
- **Summary:** naga already accepts `let` bindings of textures and samplers. The PR adds `texture_and_sampler_let` to `ImplementedLanguageExtension` in `naga-types/src/wgsl.rs` and `WgslLanguageFeatures::TextureAndSamplerLet` (bit `1 << 5`) with both backend mappings, and moves `shader,validation,decl,let:*` and the `requires` case from `fail.lst` to `test.lst`. Fixes [#8872](https://github.com/gfx-rs/wgpu/issues/8872) (flagged by ErichDonGubler for Firefox bug 2009864). The LLM Use section says Claude proofread the code and description.
- **Findings:**
  1. [medium] Conflicts with [#11140](https://github.com/gfx-rs/wgpu/issues/11140): both add a `WgslLanguageFeatures` flag at `1 << 5` and edit the same lines in `naga-types/src/wgsl.rs`, `wgpu/src/api/instance.rs`, both backends and the CTS lists. The second to land must use `1 << 6`.
  2. [low] No naga test for `let` of a texture or sampler in this PR; coverage comes from the CTS lists.
  3. [low] sagudev's inline comment suggests using `WgslLanguageFeatures::from_name` in `wgpu/src/backend/webgpu.rs`, in a separate PR.
- **To land:** member approval.
- **Move-along action:** approve and queue. Land it before [#11140](https://github.com/gfx-rs/wgpu/issues/11140), and tell the [#11140](https://github.com/gfx-rs/wgpu/issues/11140) author to rebase to `1 << 6`.
- **Depth:** full.

#### [#11117](https://github.com/gfx-rs/wgpu/issues/11117): [naga spv-out] Polyfill 16-bit integer shader I/O without `StorageInputOutput16` ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI red (1 failed); last update 2026-11-25.
- **Waiting:** 5 days, since 2026-11-25 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; A small mechanical fix for invalid SPIR-V with `SHADER_I16` I/O ([#10078](https://github.com/gfx-rs/wgpu/issues/10078)), a native-only feature with a limited audience.
- **Waiting on:** maintainer. No review and no comment.
- **Last activity:** 2026-11-25, atorcam102, opened the PR (single commit).
- **Approvals:** none
- **CI:** red: "Test Windows x86_64" failed because attempt 1 was cancelled and the retry step was skipped. The PR did not cause this; rerun the job.
- **Summary:** With `use_storage_input_output_16: false`, the SPIR-V writer declares `i16`/`u16` scalar and vector I/O variables as `i32`/`u32` and converts with `OpSConvert`/`OpUConvert`, as it already does for `f16` with `OpFConvert`. The polyfill map stores the conversion opcode for each variable. wgpu-hal sets the option only when `SHADER_F16` is on, so before this PR a device with `SHADER_I16` and no `SHADER_F16` got 16-bit I/O variables without the capability. A new rspirv test checks the capability and counts the conversions in both modes.
- **Findings:**
  1. [low] `naga/src/back/spv/mod.rs:1105` The doc comment of `Options::use_storage_input_output_16` says that the option is for `f16` I/O only. It now covers `i16` and `u16` too. The names `f16_polyfill`, `io_var_to_f32_type`, `get_f32_io_type` and `needs_f16_polyfill` are also out of date; a rename can be a separate commit.
  2. [low] `CHANGELOG.md:334` The entry links to issue [#10078](https://github.com/gfx-rs/wgpu/issues/10078), not to the PR.
  3. [low] The PR body has no "LLM Use" section and no agent-disclosure boxes.
  - Checked: integer I/O keeps its `Flat` decoration because `write_binding` is unchanged; the capability code in `writer.rs` adds `StorageInputOutput16` only when the option is true, so the polyfill path does not request it.
- **To land:** Rerun the Windows job. Fix the doc comment and the changelog link (agent fix). Maintainer review.
- **Move-along action:** Rerun CI and review; it is close to "Land as is".
- **Depth:** full

#### [#11118](https://github.com/gfx-rs/wgpu/issues/11118): [msl-out] Fix `modf`/`frexp` using incorrect type names for output ([@ErichDonGubler](https://github.com/ErichDonGubler))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-25.
- **Waiting:** 4 days, since 2026-11-26 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; The diff is small, and without it `modf` and `frexp` on `f16` give wrong helper types on Metal and HLSL, which the CTS shows.
- **Waiting on:** a maintainer, for a first review.
- **Last activity:** 2026-11-26, ErichDonGubler updated the PR.
- **Approvals:** none
- **CI:** green.
- **Summary:** The MSL and HLSL writers made the helper functions for `modf` and `frexp` with `float` (or `double`) parameter types, also for `f16`. The PR uses `Scalar::to_msl_name` and `Scalar::to_hlsl_str` to get `half`. It adds an `f16-modf` snapshot test and enables 24 `modf` `f16` CTS tests. This follows [#10784](https://github.com/gfx-rs/wgpu/issues/10784) (merged on trunk on 2026-11-23), which enabled the same tests for `f32`; the PR is not a duplicate of it. Claude wrote most of the code; the author inspected it.
- **Findings:**
  1. [low] `CHANGELOG.md:296` The entry is in "Changes", subsection "Metal", next to API changes. It is a bug fix in naga, and it also changes the HLSL output, so it belongs in "Bug Fixes", subsection "naga", and should name HLSL too. The HLSL commit is called "refactor", but it changes the HLSL output for `f16` from `float` to `half`.
  2. [low] Only `modf` has a snapshot and CTS tests for `f16`. The `frexp` path has the same change and no test.
- **To land:** Agent fix: move the CHANGELOG entry to "Bug Fixes" / naga and mention HLSL. Optional: add `frexp` to the `f16` snapshot.
- **Move-along action:** Review; ask for the CHANGELOG move.
- **Depth:** full (snapshots sampled: the MSL and HLSL outputs of `f16-modf`)

#### [#11119](https://github.com/gfx-rs/wgpu/issues/11119): [naga wgsl-in] Report `@group`/`@binding` on non-`var` declarations ([@engrmnaveed](https://github.com/engrmnaveed))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-25.
- **Waiting:** 5 days, since 2026-11-25 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A small parser change that replaces an `Error::Internal` with a correct diagnostic, and it does not change which shaders are accepted.
- **Waiting on:** maintainer review; the author must rebase.
- **Last activity:** 2026-11-25, engrmnaveed, opened the PR.
- **Approvals:** none
- **CI:** green. The conflict is only in `CHANGELOG.md`.
- **Summary:** `@group(0) @binding(0)` on a struct or a function gave "Internal error: we had the attribute but no var?" with no span. The parser now keeps the spans of both attributes and reports the new `Error::ResourceBindingOnNonVariable`, "attributes `@group` and `@binding` are only valid on `var` declarations", with both spans labeled. Fixes [#9488](https://github.com/gfx-rs/wgpu/issues/9488). The agent boxes say an agent created the PR and wrote the Testing section; the author says they wrote the Description and LLM Use sections and reviewed the diff.
- **Findings:**
  1. [low] `CHANGELOG.md` conflicts with trunk.
  2. [low] The agent disclosure says "automatically created by an Agent". The repository does not allow fully agentic PRs; the author states they reviewed it.
- **To land:** rebase; member review.
- **Move-along action:** review; ask for a rebase.
- **Depth:** full.

#### [#11124](https://github.com/gfx-rs/wgpu/issues/11124): [naga] Reject out-of-range `f16` conversions in const-expressions ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-26.
- **Waiting:** 4 days, since 2026-11-26 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance high; It fixes a naga panic on untrusted WGSL (`i32(f16(65520i))` with `enable f16`, reachable from WebGPU), and the remaining fix is a one-line range check.
- **Waiting on:** maintainer review, then the author.
- **Last activity:** 2026-11-26, atorcam102, opened the PR.
- **Approvals:** none
- **CI:** green
- **Summary:** A const-expression `f16(65520i)` gave infinity, and `i32()` of that value panicked on `f16::to_i32(..).unwrap()`. Explicit conversions to `f16` now go through a new `f16_from_finite` helper that returns `ConstantEvaluatorError::Overflow` when the result is infinite. `f16` to integer conversions go through `f32` and clamp instead of `unwrap()`. `TryFromAbstract<i64> for f16` checks for infinity, because `f16::from_i64` returns `Some(inf)`. Fixes [#9499](https://github.com/gfx-rs/wgpu/issues/9499).
- **Findings:**
  1. [medium, from code] `naga/src/proc/constant_evaluator.rs` `f16_from_finite`: values in (65504, 65520) round to 65504 and are accepted, and the new test asserts that `f16(65519u)` succeeds. The WGSL spec (#floating-point-conversion) says a value outside the finite range [-65504, 65504] in a const-expression is a shader-creation error; 65519 has no finite neighbor above it, so it is outside the range. Fix: reject a finite `value` with `value.abs() > 65504.0`, and apply the same check in `TryFromAbstract<i64> for f16`. (Trunk's `TryFromAbstract<f64> for f16` has the same gap; that is not this PR.)
  2. [low] The PR template is incomplete: "I self-reviewed and fully understand this PR" is not checked, and there is no LLM Use section and no agent-disclosure lines.
  3. [low] The changelog entry links issue [#9499](https://github.com/gfx-rs/wgpu/issues/9499) instead of PR [#11124](https://github.com/gfx-rs/wgpu/issues/11124).
- **To land:** fix finding 1 and its test; the author checks the self-review box and fills in LLM Use; member review.
- **Move-along action:** ask the author for the spec range check and the template sections. Land it in either order with [#11047](https://github.com/gfx-rs/wgpu/issues/11047) (only `CHANGELOG.md` conflicts between them).
- **Depth:** full. I searched for other `unwrap()` calls in the `f16` conversion arms; none remain.

#### [#11131](https://github.com/gfx-rs/wgpu/issues/11131): [naga spv-out] Don't mark multisampled depth images as depth ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; A one-line driver workaround for pipeline creation failure on Arm Mali (r20p0), which has a limited audience.
- **Waiting on:** maintainer. No review and no comment.
- **Last activity:** 2026-11-27, matthargett, opened the PR (commit of 2026-11-26).
- **Approvals:** none
- **CI:** green
- **Summary:** The SPIR-V writer sets the `Depth` operand of `OpTypeImage` to 0, not 1, for `texture_depth_multisampled_2d`. The author found that the Mali-G52 driver fails pipeline creation (`VK_ERROR_INITIALIZATION_FAILED`) for any shader that declares such an image. The PR says that Vulkan ignores the operand. The large snapshot diff in `wgsl-image.spvasm` is renumbering: the depth multisampled image type is now the same type as the `f32` multisampled image type, so the writer emits one type fewer.
- **Findings:**
  1. [low] `naga/src/back/spv/mod.rs:379` The 7-line comment repeats the description. One or two lines that name the driver are enough.
  2. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked. The "LLM Use" section says that Claude found the failure, wrote the change, ran the tests and drafted the description. The repository does not allow fully agentic PRs. The author checked "I self-reviewed and fully understand this PR". The same applies to [#11132](https://github.com/gfx-rs/wgpu/issues/11132).
  3. [low] Not tested on desktop drivers or MoltenVK. SPIRV-Cross uses the `Depth` operand to choose the MSL texture type, so MoltenVK output changes for this texture type. This was not checked.
  - Checked: `ImageTypeFlags::DEPTH` has no other use in spv-out than the `OpTypeImage` operand (`instructions.rs:323`). Non-multisampled depth images keep `Depth` 1.
- **To land:** Rebase (CHANGELOG conflict). Shorten the comment. A maintainer must accept the agent-created PR under the policy.
- **Move-along action:** Ask matthargett to rebase and confirm that he vouches for the change; then review.
- **Depth:** full for `mod.rs` and CHANGELOG; snapshots sampled.

#### [#11132](https://github.com/gfx-rs/wgpu/issues/11132): [naga spv-out] Don't give types that contain a bool a layout ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Close
- **Release:** effort low; importance low; [#11034](https://github.com/gfx-rs/wgpu/issues/11034) removes the same decorations, except on task payload types, so this PR adds little if [#11034](https://github.com/gfx-rs/wgpu/issues/11034) lands.
- **Waiting on:** maintainer. Review requested from inner-daemons. No review and no comment.
- **Last activity:** 2026-11-27, matthargett, merged trunk into the branch. The review request is from 2026-11-29.
- **Approvals:** none
- **CI:** green
- **Summary:** The SPIR-V writer omits `ArrayStride`, `Offset` and `MatrixStride` on arrays and structs that contain a `bool`. Naga's layout gives `bool` 1 byte, and the author found that the Mali-G52 driver (r20p0) uses these strides for local and workgroup variables, so elements of `array<bool, N>` overlap and read wrong values. The PR has CTS results on the Mali device. Eleven snapshots only lose decorations (sampled `access`, `atomicOps`, `mesh-shader`).
- **Findings:**
  1. [medium, from code] `naga/src/back/spv/writer.rs:4172` `contains_bool` recurses into struct members with no memo, and the writer calls it once for each array and struct in the arena. For a struct DAG such as `S_k { a: S_{k-1}, b: S_{k-1} }` with no `bool`, one call visits 2^k leaves. `MAX_TYPE_SIZE` (`i32::MAX`) allows k near 29 with `f32` leaves, which is about 10^9 calls from a short untrusted shader. Compute the flag once in a forward pass over the arena (types come before their users), or reuse a visited set as [#11034](https://github.com/gfx-rs/wgpu/issues/11034) does.
  2. [low] No new test input has `array<bool, N>` or a struct with a `bool` in a local or workgroup variable. The snapshot changes come from existing inputs only.
  3. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked; the "LLM Use" section says that Claude found the bug, wrote the change and ran the tests. The repository does not allow fully agentic PRs.
- **To land:** Prefer [#11034](https://github.com/gfx-rs/wgpu/issues/11034) with `TaskPayload` in its no-layout list, then close this PR. If this PR lands instead: fix finding 1, add a bool-array snapshot, rebase.
- **Move-along action:** Tell matthargett that [#11034](https://github.com/gfx-rs/wgpu/issues/11034) covers this bug (except task payloads), and ask him to test [#11034](https://github.com/gfx-rs/wgpu/issues/11034) on the Mali-G52.
- **Depth:** full for `writer.rs` and CHANGELOG; snapshots sampled.

#### [#11140](https://github.com/gfx-rs/wgpu/issues/11140): [naga wgsl-in] Implement the `swizzle_assignment` language extension ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; A 1900-line change with about 560 new lines of WGSL lowering needs a careful maintainer review, and it adds a WebGPU language feature with CTS coverage.
- **Waiting on:** the author (template sections), then a maintainer review.
- **Last activity:** 2026-11-27, atorcam102, opened the PR.
- **Approvals:** none
- **CI:** green
- **Summary:** With `swizzle_assignment`, a multi-letter swizzle of a reference or pointer to a vector becomes a swizzle view. The WGSL front end lowers `v.xz = e` to: evaluate the pointer, evaluate `e`, load the vector, `Compose` the new vector, store it. Compound assignments read the selected components before the right-hand side and the vector again after it. A swizzle or a single-letter or constant index of a view composes into an `AccessIndex`; a runtime index maps to the component with a chain of `Select`s. Other uses load the view, so the IR for existing shaders does not change (no existing snapshot changes). It adds `WgslLanguageFeatures::SwizzleAssignment`, snapshot tests, error tests, a GPU test and CTS list entries. Fixes [#9159](https://github.com/gfx-rs/wgpu/issues/9159).
- **Findings:**
  1. [medium] The PR template is incomplete: "I self-reviewed and fully understand this PR" is not checked, and there is no LLM Use section and no agent-disclosure lines. For a change of this size, ask the author for both before review.
  2. [medium] Conflicts with [#11108](https://github.com/gfx-rs/wgpu/issues/11108): both use `WgslLanguageFeatures` bit `1 << 5` and edit the same lines in `naga-types/src/wgsl.rs`, `wgpu/src/api/instance.rs`, both backends and the CTS lists.
  3. [low] The PR states one divergence from the spec: an out-of-range override-expression index into a swizzle view is handled as a runtime index (bounds-check policy), not a pipeline-creation error.
- **To land:** author fills in the template; rebase after [#11108](https://github.com/gfx-rs/wgpu/issues/11108) and use `1 << 6`; member review of `naga/src/front/wgsl/lower/mod.rs`.
- **Move-along action:** ask the author for the LLM Use section and the self-review box; then assign a naga reviewer.
- **Depth:** targeted. I read all of `naga/src` and the API and CTS list changes. I checked the write of the whole vector, the order of evaluation for simple and compound assignment, and the out-of-range runtime index against the spec (#swizzle-assignment-section, SwizzleViewWrite and the compound-assignment note); they agree. I skipped the snapshot outputs, the error tests and the GPU test body.

#### [#11155](https://github.com/gfx-rs/wgpu/issues/11155): [naga] Implement wgpu_int64 enable extension ([@joe-meyer](https://github.com/joe-meyer))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-28.
- **Waiting:** 2 days, since 2026-11-28 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs a decision on a breaking change for native `i64`/`u64` users and conflicts with [#11048](https://github.com/gfx-rs/wgpu/issues/11048), and nothing is broken without it.
- **Waiting on:** maintainer decision.
- **Last activity:** 2026-11-28, joe-meyer, opened the PR and pushed a changelog fix.
- **Approvals:** none
- **CI:** green
- **Summary:** Adds a `wgpu_int64` enable extension, mapped to `Capabilities::SHADER_INT64`, that WGSL needs before `i64`, `u64`, or the `li`/`lu` suffixes. The WGSL backend writes `enable wgpu_int64;` for 64-bit integer scalar, vector, matrix and atomic types, and for 64-bit integer literals through a new public `Module::uses_int64_literals()`. Tests, snapshot inputs and 64-bit GPU tests get the directive. The changelog has a breaking-change entry. Follow-up to [#8975](https://github.com/gfx-rs/wgpu/issues/8975) and [#10982](https://github.com/gfx-rs/wgpu/issues/10982) (`wgpu_f64`).
- **Findings:**
  1. [medium] Decision: the PR makes the directive required at once, so every native WGSL shader that uses `i64`/`u64` breaks in v31. `wgpu_f64` ([#10982](https://github.com/gfx-rs/wgpu/issues/10982)) did the same. The author offers a phased rollout instead.
  2. [medium] Agent-written PR: both agent boxes are checked. The body still starts with a hidden HTML comment addressed to the author: "DRAFT for you to rewrite. Not posted anywhere." It asks the author to "rewrite it in your own words". The author wrote only the LLM Use section. The repository does not allow fully agentic PRs and asks for a hand-written description.
  3. [medium] Conflicts with [#11048](https://github.com/gfx-rs/wgpu/issues/11048) in five files, including a modify/delete conflict on `naga/src/front/wgsl/parse/directive/enable_extension.rs`.
  4. [low] The same literal-only gap exists for `f64` and `f16` on trunk (the author says so and offers a separate fix).
- **To land:** decide on immediate versus phased; decide the order with [#11048](https://github.com/gfx-rs/wgpu/issues/11048) and rebase; the author rewrites the description; member review.
- **Move-along action:** decide whether to gate `i64`/`u64` for v31. If yes, land [#11048](https://github.com/gfx-rs/wgpu/issues/11048) first and ask the author to rebase and rewrite the description.
- **Depth:** full for `naga/src`, `wgpu-types` and the test helper; I skipped the snapshot and test-input edits that only add the directive.

#### [#11157](https://github.com/gfx-rs/wgpu/issues/11157): naga: read GLSL.std.450 integer ops with the opcode's signedness in spv-in ([@edenreich](https://github.com/edenreich))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-28.
- **Waiting:** 2 days, since 2026-11-28 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; The code is small and correct, but the PR is agent-written and needs a policy decision, and the bug affects spv-in users only.
- **Waiting on:** a maintainer, for a review and a decision on the agent-written PR policy.
- **Last activity:** 2026-11-28, the author opened the PR and pushed one commit.
- **Approvals:** none. A member approval is necessary.
- **CI:** green.
- **Summary:** GLSL.std.450 `UMin`, `UMax`, `UClamp`, `FindUMsb` and the signed ops take their signedness from the opcode, not from the operand types. spv-in mapped them to naga math functions with the operands unchanged, so mixed operands failed validation and `UMin` on signed operands became a signed `min`. naga's own SPIR-V writer emits both shapes under `BoundsCheckPolicy::Restrict`, so naga output did not round-trip. The PR casts integer operands to the opcode's kind with `Expression::As` and casts the result back to the declared result type, and adds a spvasm snapshot.
- **Findings:**
  1. [medium] Agent policy: both boxes "automatically created by an Agent" and "description was automatically written by an Agent" are checked. The author says Claude Fable 5.1 wrote the code, tests and description under the author's direction, and the author reviewed it. The repository does not allow fully agentic PRs, so the maintainer must decide if this PR is acceptable.
  2. [low] `CHANGELOG.md` The conflict with trunk is only in `CHANGELOG.md` (checked with `git merge-tree`). The entry is long and has a "Previously" sentence; it can be one sentence.
  3. [low] `naga/src/front/spv/next_block.rs:16` I checked the cast logic: only `Sint` and `Uint` operands of the other kind get a cast, the width stays the same, and same-width `As` between `i32` and `u32` keeps the bits in all backends. Float or bool operands go to the validator unchanged. No problem found.
- **To land:** a policy decision; a rebase for `CHANGELOG.md`; a member review and approval.
- **Move-along action:** Decide if the agent-written PR is acceptable; if yes, review the 80-line change.
- **Depth:** full

#### [#11164](https://github.com/gfx-rs/wgpu/issues/11164): fix(naga): parse `--` in expressions as two minus signs ([@ekarad1um](https://github.com/ekarad1um))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A 60-line parser fix for a spec corner (`a--b`, `--c`) that no common shader uses.
- **Waiting on:** maintainer review; the author must rebase.
- **Last activity:** 2026-11-29, ekarad1um, opened the PR.
- **Approvals:** none
- **CI:** green. The conflict is only in `CHANGELOG.md`.
- **Summary:** WGSL context-aware tokenization makes `--` a token only at the end of a decrement statement; in an expression it is two `-` tokens ([gpuweb/gpuweb#4669](https://github.com/gpuweb/gpuweb/issues/4669)). A new `Lexer::split_decrement` consumes the first `-` and pushes the second back onto the token stack. The unary-expression parser and the additive level of `parse_binary_op` use it. Decrement statements go through `lhs_expression` and do not change. Item 5 of [#10648](https://github.com/gfx-rs/wgpu/issues/10648). The LLM Use section says Claude assisted and the author reviewed.
- **Findings:**
  1. [low] `CHANGELOG.md` conflicts with trunk.
- **To land:** rebase; member review.
- **Move-along action:** review; ask for a rebase.
- **Depth:** full. I checked `split_decrement` against the token stack and `last_end_offset` handling in `peek`/`next_impl`; the push-back is the same as `peek`.

#### [#11165](https://github.com/gfx-rs/wgpu/issues/11165): fix(naga): let `const_assert` conditions accepts parenthesized subexpressions ([@ekarad1um](https://github.com/ekarad1um))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (no author action after the last review contact). Last review contact: 2026-11-29, sagudev, review approved.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A 15-line removal that fixes a WGSL grammar bug in a rare statement form.
- **Waiting on:** member approval; the author must rebase.
- **Last activity:** 2026-11-29, sagudev, approved.
- **Approvals:** sagudev (COLLABORATOR). The review decision is `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green. The conflict is only in `CHANGELOG.md`.
- **Summary:** naga treated a `(` after `const_assert` as optional parentheses around the whole condition, so `const_assert (x & 1) == 0;` failed. The WGSL grammar is `const_assert expression`. The PR removes the special case at module and function scope and parses an expression; `const_assert(x);` still parses as a parenthesized expression. Adds cases to `const_assert.wgsl`.
- **Findings:**
  1. [low] `CHANGELOG.md` conflicts with trunk and with [#11164](https://github.com/gfx-rs/wgpu/issues/11164).
- **To land:** rebase; member approval.
- **Move-along action:** approve after the rebase.
- **Depth:** full.

#### [#11171](https://github.com/gfx-rs/wgpu/issues/11171): [hlsl] Just set the tracker to be initialized instead of or-ing it. ([@Vecvec](https://github.com/Vecvec))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance normal; It is a one-line fix for wrong ray query results on DX12 when a shader uses one query two times, and ray queries are an experimental feature.
- **Waiting on:** the author, for a CHANGELOG entry; then a maintainer.
- **Last activity:** 2026-11-30, Vecvec merged trunk into the branch.
- **Approvals:** none
- **CI:** green.
- **Summary:** Fixes [#11156](https://github.com/gfx-rs/wgpu/issues/11156). With ray query initialization tracking, `rayQueryInitialize` in HLSL ORed the `INITIALIZED` bit into the tracker. The `FINISHED` bit of an earlier traversal stayed set, so a second `rayQueryProceed` on the same query did nothing. The PR stores `INITIALIZED` instead, which is what the SPIR-V and MSL backends do. Three HLSL snapshots change by one line each. The test is in [#11170](https://github.com/gfx-rs/wgpu/issues/11170) (open, same author); the later of the two PRs gets the test. No LLM use.
- **Findings:**
  1. [low] `CHANGELOG.md` No entry. The fix changes behavior that users see on DX12 (see [#11156](https://github.com/gfx-rs/wgpu/issues/11156)), so it needs one.
  2. [low] No test in this PR; the description says [#11170](https://github.com/gfx-rs/wgpu/issues/11170) adds the harness.
- **To land:** Agent fix: add a CHANGELOG entry; land the test with [#11170](https://github.com/gfx-rs/wgpu/issues/11170).
- **Move-along action:** Ask for a CHANGELOG entry, then approve.
- **Depth:** full

#### [#11180](https://github.com/gfx-rs/wgpu/issues/11180): Fix performance decrease with dynamically indexed const arrays on glsl Frontend ([@kunlinglio](https://github.com/kunlinglio))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; A small glsl-in performance change that needs a test and a changelog entry, for GLSL users with large constant tables only.
- **Waiting on:** a maintainer, to confirm the approach; the author then adds tests, as the description says.
- **Last activity:** 2026-11-30, the author opened the PR.
- **Approvals:** none. A member approval is necessary.
- **CI:** green.
- **Summary:** glsl-in copies a global `const` array into a new local variable each time the array has a dynamic index ([#11125](https://github.com/gfx-rs/wgpu/issues/11125)). For a large table, this copy is slow (36.7 ms to 0.55 ms on Apple M5 Pro, as the author measured). The PR indexes the constant array value directly and keeps the local-variable proxy for other composites, such as matrices. The validator allows dynamic `Access` on array values, and the WGSL front end already makes such IR.
- **Findings:**
  1. [medium] `naga/tests/out/wgsl/glsl-global-constant-array.frag.wgsl` No test covers the new path (from code). The only changed snapshot uses `array[i];` with an unused result, so its output now has no access at all. A test needs a used result and outputs for SPIR-V, MSL and HLSL. The SPIR-V writer must spill the value array to index it dynamically, so on Vulkan the cost can stay the same as before.
  2. [low] `naga/src/front/glsl/context.rs:1040` The proxy stays for matrices, but the validator also allows dynamic `Access` on value matrices. The PR does not say why matrices need the proxy. The PR also deletes the old comment that explained the proxy.
  3. [low] No `CHANGELOG.md` entry.
- **To land:** a snapshot test with a used dynamic index for all backends; a changelog entry; a member review.
- **Move-along action:** Tell the author that the approach is acceptable and ask for the test.
- **Depth:** full

## Metal

#### [#9645](https://github.com/gfx-rs/wgpu/issues/9645): [metal] synchronize acceleration structure builds using fences ([@jtbirdsell](https://github.com/jtbirdsell))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-20.
- **Waiting:** 160 days, since 2026-06-23 (no author action after the last review contact). Last review contact: 2026-06-23, Vecvec, comment.
- **Verdict:** Close
- **Release:** effort low; importance low; Close this PR and land [#10292](https://github.com/gfx-rs/wgpu/issues/10292), which carries the same fix with tests.
- **Waiting on:** jtbirdsell (answer acoliver's offer of 2026-11-20 to close this PR in favour of [#10292](https://github.com/gfx-rs/wgpu/issues/10292)). Then a maintainer, to close this PR or [#10292](https://github.com/gfx-rs/wgpu/issues/10292). No maintainer or author reply after 2026-11-20.
- **Last activity:** 2026-11-20, acoliver (no association), comment: the fix is the first commit of [#10292](https://github.com/gfx-rs/wgpu/issues/10292) with no change, rebased, with regression tests and CHANGELOG credit. acoliver offers to close [#9645](https://github.com/gfx-rs/wgpu/issues/9645) in favour of [#10292](https://github.com/gfx-rs/wgpu/issues/10292), or the reverse. The last maintainer-side activity was 2026-06-23, Vecvec: the fix works on their phone, but "a race when splitting the encoder" exists.
- **Approvals:** none. Vecvec (assigned) left a COMMENTED review on 2026-06-17 ("The code looks good"). Review decision: REVIEW_REQUIRED.
- **CI:** green, but on a June base.
- **Summary:** Makes `place_acceleration_structure_barrier` split the Metal acceleration structure (AS) encoder: `updateFence:` on one lazily created `MTLFence` for each hal encoder, then `waitForFence:` at the start of the next AS encoder in the same command buffer. It also splits before `read_acceleration_structure_compact_size` if the open encoder has builds. Fixes [#9215](https://github.com/gfx-rs/wgpu/issues/9215) for builds in the same hal command buffer. [#10292](https://github.com/gfx-rs/wgpu/issues/10292) carries this commit with no change to the code.
- **Findings:**
  1. [medium, from code] The race that Vecvec reported is not fixed here. The pending wait is cleared at `end_encoding` and `discard_encoding` on purpose, so builds in different hal command buffers are not ordered: separate submissions, separate `CommandEncoder`s, or a compute or render pass between the BLAS and TLAS builds (wgpu-core gives each pass its own hal command buffer, `wgpu-core/src/command/mod.rs` `open_pass`). acoliver's analysis in [#10292](https://github.com/gfx-rs/wgpu/issues/10292) says that this is Vecvec's race. Vecvec did not confirm this.
  2. [medium] No in-tree regression test. [#10292](https://github.com/gfx-rs/wgpu/issues/10292) adds three `issue_9215` GPU tests.
  3. [medium] `wgpu-hal/src/metal/command.rs` `read_acceleration_structure_compact_size`: the hal works around a missing barrier in wgpu-core. wgpu-core reads the compacted size directly after the BLAS build with only a buffer transition between them (`wgpu-core/src/command/ray_tracing.rs` `build_blas`). Decide whether to add the barrier in wgpu-core, because other backends can have the same gap (see [#10292](https://github.com/gfx-rs/wgpu/issues/10292)).
  4. [low] Ordering is only between AS encoders. Ordering from AS builds to later passes that use the TLAS depends on Metal's hazard tracking.
  5. [low] `newFence().unwrap()` panics if the allocation fails. Other paths in this file do the same.
- **Overlap with [#10292](https://github.com/gfx-rs/wgpu/issues/10292):** [#10292](https://github.com/gfx-rs/wgpu/issues/10292) (ready since 2026-11-20, acoliver) has this PR's commit as its first commit, with the same code, rebased on trunk. Its second commit adds only the regression tests, a doc comment and a CHANGELOG entry that credits jtbirdsell. [#10292](https://github.com/gfx-rs/wgpu/issues/10292) is the form of this fix to land. Land one of the two, not both.
- **To land:** none here. Land [#10292](https://github.com/gfx-rs/wgpu/issues/10292) and close this PR, unless jtbirdsell wants to land it here (then: rebase, port the `issue_9215` tests from [#10292](https://github.com/gfx-rs/wgpu/issues/10292)).
- **Move-along action:** ask Vecvec to review [#10292](https://github.com/gfx-rs/wgpu/issues/10292) and to say if the phone race is the separate-command-buffer case. Close this PR when [#10292](https://github.com/gfx-rs/wgpu/issues/10292) lands, with thanks to jtbirdsell.
- **Depth:** full (68 lines, 2026-11-06). The overlap with [#10292](https://github.com/gfx-rs/wgpu/issues/10292) was checked on 2026-11-20. Not re-reviewed on 2026-11-30 (no new code).

#### [#9679](https://github.com/gfx-rs/wgpu/issues/9679): Use Metal ICBs for multi-draw indirect count ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-09.
- **Waiting:** 24 days, since 2026-11-06 (author replied after the last review contact). Last review contact: 2026-11-05, cwfitzgerald, review changes_requested.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; It needs a rebase, core validation of count-draw arguments and Metal hardware tests.
- **Waiting on:** author (rebase onto trunk, open findings), then cwfitzgerald to re-review. The 2026-11-05 "changes requested" review still stands.
- **Last activity:** 2026-11-09, matthargett, inline reply pointing to [#10890](https://github.com/gfx-rs/wgpu/issues/10890). 4 days.
- **Approvals:** none (cwfitzgerald: changes requested, 2026-11-05)
- **CI:** red, infra. "Test Mac aarch64" failed on HTTP 504 tool downloads. "Test Windows x86_64 (attempt 1)" failed in `compile_fail` because the `mach-dxcompiler-rs` build script panicked, and no retry ran. Has conflicts: a textual conflict in `wgpu-hal/src/metal/mod.rs` (confirmed with `git merge-tree`).
- **Summary:** Exposes `MULTI_DRAW_INDIRECT_COUNT` on Metal. Count draws run through a GPU-generated ICB with a GPU-clamped execution range. Pipelines that cannot run in an ICB fall back to a GPU-clamped, zero-padded copy of the arguments and a CPU loop of `max_count` indirect draws. The PR also adds `wgt::INDIRECT_BUFFER_OFFSET_ALIGNMENT` and count-buffer offset validation on all backends. The Deno changes are now removed from this PR; the diff from the merge base touches no `deno_webgpu` file.
- **Findings:**
  1. [high, interaction] Semantic conflict with [#10506](https://github.com/gfx-rs/wgpu/issues/10506) (unchanged): [#10506](https://github.com/gfx-rs/wgpu/issues/10506) appends count draws to the pass's command buffer when indirect validation is off, so the ICB range and clamped args are produced after the pass that uses them. Fix it in [#10506](https://github.com/gfx-rs/wgpu/issues/10506).
  2. [medium] `wgpu-core/src/command/render.rs` (`multi_draw_indirect_count`) Count-draw arguments are not validated. Metal clamps only the count, and Metal does not guarantee bounds-checked vertex or index fetch. So count draws through the safe `wgpu` API can read out of bounds on Metal. Reasoned from code; not run.
  3. [medium] `wgpu-hal/src/metal/icb.rs` The fallback allocates a new private buffer of `max_count * stride` bytes on every count-draw call and issues `max_count` CPU indirect draws. This is a performance cliff.
  4. [low] `wgpu-types/src/features.rs:570-584` The doc still says the feature implies that multi-draws are not emulated. The new Metal paragraph contradicts it.
  5. [low] `wgpu-hal/src/metal/adapter.rs:133` If the ICB kernels fail to compile, device creation fails with `DeviceError::Unexpected` when the feature was requested.
  6. [low] `wgpu-hal/src/metal/icb.rs:1211` The `max_count * words_per_draw` `u32` multiply can overflow with a 16 GiB or larger indirect buffer.
  7. [low] There is no validation test for the unaligned count-buffer offset error in this PR ([#10890](https://github.com/gfx-rs/wgpu/issues/10890) adds one).
  8. [low] Overlap with [#10890](https://github.com/gfx-rs/wgpu/issues/10890): both add the same alignment constant, error variant and CHANGELOG line.
- **To land:** rebase onto trunk (conflict in `wgpu-hal/src/metal/mod.rs`). Decide on count-draw argument validation on Metal. Fix the feature doc. Pool or document the fallback buffer. Guard the multiply. Rerun CI. Coordinate with [#10506](https://github.com/gfx-rs/wgpu/issues/10506) and [#10890](https://github.com/gfx-rs/wgpu/issues/10890).
- **Move-along action:** ask the author to rebase, then re-review the Deno-free diff (cwfitzgerald).
- **Depth:** targeted. I reviewed the delta (Deno removal and trunk merge) and re-checked each old finding at the current head. I did not re-review `icb.rs` or the test file, which did not change since 11-05.

#### [#9876](https://github.com/gfx-rs/wgpu/issues/9876): Query Subgroup Size on Metal ([@Vollkornaffe](https://github.com/Vollkornaffe))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, teoxoy, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; Teoxoy plans to merge after small nits, but the PR needs a rebase and a decision on a feature flag, and it adds a Metal-only query.
- **Waiting on:** author (Vollkornaffe): the two nits of teoxoy, the rebase, and an answer on a feature for the query. teoxoy (assigned) will merge after the nits. The maintainers also decide if the query needs a feature (teoxoy is unsure).
- **Last activity:** 2026-11-30, teoxoy (MEMBER), review and comments: "Looks good overall", he will merge when the nits are addressed. Inline: skip the test on the other backends through `TestParameters` (`tests/tests/wgpu-gpu/pipeline.rs`), and remove the comment in `wgpu/src/backend/webgpu.rs` because it will become stale. He first said that no feature is needed (separate entry point, not in the remoting crate, return type is always an `Option`), then said a feature may be useful so that users and tests can query it, because all other functionality that is not always available has a feature. The last author commit is from 2026-10-30.
- **Approvals:** none (teoxoy left a COMMENTED review; review decision REVIEW_REQUIRED)
- **CI:** green (65 pass, 2 neutral); the PR has conflicts with trunk.
- **Summary:** Adds a public `wgpu::ComputePipeline::get_subgroup_size() -> Option<u32>`, a new hal `ComputePipeline` trait with a blanket `DynComputePipeline` impl, and a wgpu-core accessor. Metal returns `threadExecutionWidth`. All other backends return `None`.
- **Findings:**
  1. [medium] API shape: a new non-WebGPU public method on a core type, with no feature gate. It returns `None` on all backends except Metal. The related gpuweb issue ([#6278](https://github.com/gfx-rs/wgpu/issues/6278)) is still open. teoxoy accepts the shape and the name on 2026-11-30. The open question is whether to add a feature for it. If yes, the author must add a `wgpu-types` feature and the tests must use it.
  2. [low] `CHANGELOG.md`: the entry is under the "Metal" section, but it adds cross-backend public API (`wgpu` and the custom-backend `ComputePipelineInterface`, which is breaking for custom backends). It belongs in General/New Features.
  3. [low] `wgpu-hal/src/vulkan/mod.rs`: always returns `None`. Vulkan could report a value when `min_subgroup_size == max_subgroup_size`, or when a required size was set. This is not required, but without it the API is Metal-only in practice.
  4. [low] `wgpu-hal/src/lib.rs`: the new `pub trait ComputePipeline` has no trait-level doc. sagudev's last thread is unresolved, although the author addressed it.
  5. [low] `tests/tests/wgpu-gpu/pipeline.rs` The test must skip the other backends through `TestParameters` (teoxoy, 2026-11-30). `wgpu/src/backend/webgpu.rs` The comment is stale (teoxoy, 2026-11-30).
- **To land:** the author fixes the two nits, rebases, and adds a feature if the maintainers want one. Move the CHANGELOG entry. Optionally add the Vulkan value.
- **Move-along action:** decide with teoxoy if the query needs a feature, then tell the author. teoxoy is the reviewer; jimblandy does not need to review.
- **Depth:** full for non-test code (2026-11-06). Skimmed the test file (146 lines). Not re-reviewed on 2026-11-30 (no new code).

#### [#10287](https://github.com/gfx-rs/wgpu/issues/10287): [metal] fix BLAS transform layout, duplicate-intersection flag and ray query culling flags ([@acoliver](https://github.com/acoliver))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; A real review of a naga commit and a hal commit is necessary, and the fixes are for wrong results in experimental Metal ray tracing, which has a limited audience.
- **Waiting on:** maintainer (review; no reviewer is assigned and no member has commented). Author: rebase for the `CHANGELOG.md` conflict, and for [#11168](https://github.com/gfx-rs/wgpu/issues/11168) if [#11168](https://github.com/gfx-rs/wgpu/issues/11168) lands first.
- **Last activity:** 2026-11-22, matthargett, comment on [#10289](https://github.com/gfx-rs/wgpu/issues/10289): he tested the full acoliver stack ([#10287](https://github.com/gfx-rs/wgpu/issues/10287), [#10288](https://github.com/gfx-rs/wgpu/issues/10288), [#10289](https://github.com/gfx-rs/wgpu/issues/10289), [#10292](https://github.com/gfx-rs/wgpu/issues/10292)) on an A18 Pro and an A14; the new transform test runs and passes on both. The last push to this PR was 2026-11-20.
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** green (66 passed). The GPU test `ray_tracing::transform::blas_transform_and_culling` runs on Vulkan llvmpipe. Metal CI (paravirtual device) has no ray tracing, so no Metal ray tracing code runs in CI.
- **Summary:** Fixes three Metal ray tracing bugs that are on trunk. (1) `wgpu-hal/src/metal/conv.rs` sets `transformationMatrixLayout = RowMajor` when a BLAS triangle geometry has a transform; Metal reads column-major by default and wgpu gives row-major 3x4. Because of this setter, the ray tracing gate becomes tvOS 18.1 and visionOS 2.1. (2) It calls the setter `setAllowDuplicateIntersectionFunctionInvocation` in place of the getter, so `NO_DUPLICATE_ANY_HIT_INVOCATION` has an effect. [#11168](https://github.com/gfx-rs/wgpu/issues/11168) makes the same fix. (3) A separate naga commit makes MSL output forward `CULL_BACK_FACING`, `CULL_FRONT_FACING`, `SKIP_TRIANGLES` and `SKIP_AABBS` to `intersection_params`. Adds a hal unit test, a GPU test and 5 regenerated MSL snapshots. The base is trunk `e801fa21`. The head is `01201aaa`, the same commits as on 2026-11-20.
- **Findings:**
  1. [medium] Same fix as [#11168](https://github.com/gfx-rs/wgpu/issues/11168). Both PRs change the same two hunks of `wgpu-hal/src/metal/conv.rs` (the triangle arm near line 444 and the AABB arm near line 474) from the getter to `setAllowDuplicateIntersectionFunctionInvocation(!flags.contains(NO_DUPLICATE_ANY_HIT_INVOCATION))`. The behavior of the two versions is identical; only the formatting differs. Both add a `CHANGELOG.md` line in the Metal section at the same position. [#11168](https://github.com/gfx-rs/wgpu/issues/11168) has two approvals (one member) and is mergeable. If [#11168](https://github.com/gfx-rs/wgpu/issues/11168) lands first, this PR must rebase: take [#11168](https://github.com/gfx-rs/wgpu/issues/11168)'s form of the two hunks, remove "and `NO_DUPLICATE_ANY_HIT_INVOCATION` having no effect" from its CHANGELOG entry, and remove the flag from the title and description. Keep the `allowDuplicateIntersectionFunctionInvocation` assertions in the hal unit test: they are the only test of [#11168](https://github.com/gfx-rs/wgpu/issues/11168)'s fix. From code.
  2. [low] `naga/src/back/msl/ray.rs:316`: if a shader sets both `CULL_BACK_FACING` and `CULL_FRONT_FACING`, MSL culls back faces only. The same applies to `SKIP_TRIANGLES` with `SKIP_AABBS` (triangles only). SPIR-V passes both bits to the driver. The flags are runtime values, so naga cannot reject them. This matches the style of the opacity code above it. A short comment would help.
  3. [low] `wgpu-hal/src/metal/adapter.rs:1351`: the tvOS and visionOS floor for ray tracing goes from 18.0 and 2.0 to 18.1 and 2.1. The description cites the SDK header for `transformationMatrixLayout`. I did not check the header (objc2-metal 0.3.2 does not record availability). The CHANGELOG entry states the change.
  4. [low] The hal test `blas_geometry_transform_layout_and_duplicate_invocations` returns with a pass when no Metal device or no ray tracing is present. On CI it is a no-op. The GPU test has the same limit on Metal CI. matthargett ran it on an A18 Pro and an A14 (2026-11-22).
  5. [low] `SKIP_AABBS` is forwarded but not tested at run time (the description says this).
  6. [low] The GPU test checks culling against the `front_face` value of the hit that is not culled. It proves that the culling and `front_face` agree; it does not prove the winding convention. This is acceptable for this PR.
  7. [low] [#11170](https://github.com/gfx-rs/wgpu/issues/11170) adds `mod ray_query;` and `ray_query::all_tests` in `tests/tests/wgpu-gpu/ray_tracing/mod.rs` on lines next to this PR's `mod transform;` and `transform::all_tests`. The rebase can have a small conflict there.
- **Agent disclosure:** both boxes are checked ("automatically created by an Agent", "description was automatically written by an Agent"). LLM Use: agents wrote the code and tests under the author's direction; the author reviewed the results and ran an independent agent review; the author edited the description. "I self-reviewed and fully understand this PR" is checked.
- **To land:** rebase (`CHANGELOG.md`; and the [#11168](https://github.com/gfx-rs/wgpu/issues/11168) hunks if [#11168](https://github.com/gfx-rs/wgpu/issues/11168) lands first, as finding 1 says). Member review of the naga commit and the hal commit. The author asks for a rebase merge; the two commits are separate.
- **Move-along action:** land [#11168](https://github.com/gfx-rs/wgpu/issues/11168) first, then ask acoliver to rebase and drop the duplicate-flag change; ask Vecvec to review the transform and culling fixes.
- **Depth:** full (460 lines; 5 snapshot files checked by sampling one). No new commits since the review of 2026-11-20; old findings checked against the same head.

#### [#10289](https://github.com/gfx-rs/wgpu/issues/10289): [metal] advertise extended vertex formats and acceleration structure binding arrays ([@acoliver](https://github.com/acoliver))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-25.
- **Waiting:** 5 days, since 2026-11-25 (no author action after the last review contact). Last review contact: 2026-11-25, Vecvec, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance low; It adds two new Metal features that need a split, a maintainer decision and tests on more Apple devices, and no user is blocked without them.
- **Waiting on:** author (split the PR, as Vecvec asked on 2026-11-25). Then Vecvec (assigned) and a maintainer decision on the extended vertex formats.
- **Last activity:** 2026-11-25, Vecvec (member, assigned the same day by ErichDonGubler): split this PR into one for extended vertex formats and one for acceleration structure binding arrays. Apple does not document the allowed formats, so the earlier decision was to not advertise the feature; to expose it, he wants wide testing of all exposed formats on many devices. On 2026-11-22 matthargett reported that the full stack passes on an A18 Pro and an A14 (ray tracing tests, including the extra-format tests) and on an A12 and an A10X (ray tracing tests skip).
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** green (66 success, 2 neutral, 1 skipped).
- **Summary:** Three commits; the first, `8a2ce457`, is [#10288](https://github.com/gfx-rs/wgpu/issues/10288) with no change (same SHA). The PR's own commits are `41bd2d3e` (advertise `EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS` on Metal, with a Metal-only stride rule in wgpu-core; +369/-18) and `fd478dda` (`ACCELERATION_STRUCTURE_BINDING_ARRAY` on Metal with tier 2 argument buffers: MSL 2.4 emission, the `map_resource_usage` arm, the feature and the element limit; +476/-162). Adds GPU tests for each extended format, the Metal stride rule, and constant and non-uniform TLAS array indexing. The author tested on an M4 Max; matthargett tested on A-series devices. Asks for rebase merge. Agent disclosure: both boxes are checked; the LLM section matches [#10288](https://github.com/gfx-rs/wgpu/issues/10288).
- **Findings:**
  1. [medium] Scope: Vecvec asks for a split, and the code agrees. `41bd2d3e` does not depend on [#10288](https://github.com/gfx-rs/wgpu/issues/10288) (no shared files except `CHANGELOG.md` and `wgpu-types/src/features.rs`, in different hunks). `fd478dda` depends on [#10288](https://github.com/gfx-rs/wgpu/issues/10288). The "PR is minimal" box is checked.
  2. [medium] Policy: both agent-disclosure boxes are checked, the same as [#10288](https://github.com/gfx-rs/wgpu/issues/10288).
  3. [medium] `wgpu-core/src/command/ray_tracing.rs:758` A backend-specific validation rule in wgpu-core (`if state.device.backend() == wgt::Backend::Metal`, minimum stride is `size()`). It is necessary: without it a 6-byte `Snorm16x4`/`Float16x4` stride reaches Metal, which rejects it under API validation. For other formats the rule gives the same value as before. The feature is native-only. The maintainer should approve a backend check in wgpu-core, or ask for the minimum stride to come from the HAL. From code.
  4. [low] `wgpu-hal/src/metal/adapter.rs:1701` The element limit is the general `max_binding_array_elements`. The comment says that the Metal feature set tables give no separate acceleration structure limit. The tests use 8 elements only.
- Checked and correct: `wgpu-hal/src/metal/conv.rs:381` maps acceleration structures to `Read` for `useResource`, which the bindless path at `wgpu-hal/src/metal/device.rs:1215` calls for every array; that path already writes each `gpuResourceID` (`device.rs:1289-1306`). `naga/src/back/msl/writer.rs:8067` rejects the array below MSL 2.4. The feature needs ray tracing (macOS 15 / iOS 18) and tier 2 argument buffers.
- **To land:** land [#10288](https://github.com/gfx-rs/wgpu/issues/10288); split into two PRs (extended vertex formats; acceleration structure binding arrays on top of [#10288](https://github.com/gfx-rs/wgpu/issues/10288)); maintainer decision on finding 3 and on whether to advertise undocumented vertex formats; review by Vecvec. Not for this release.
- **Move-along action:** none for the maintainer until acoliver splits the PR; then Vecvec decides on the vertex formats with matthargett's device results.
- **Depth:** full (snapshot output read only for the argument buffer types; GPU test bodies read for setup and limits, not line by line). No new commits since the review of 2026-11-20; old findings checked against the same head.

#### [#10292](https://github.com/gfx-rs/wgpu/issues/10292): [metal] synchronize acceleration structure builds with a seeded fence ([@acoliver](https://github.com/acoliver))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI red (1 failed); last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; The hal change is small but a Metal ray tracing reviewer must confirm the race analysis, and it fixes wrong results in experimental Metal ray tracing.
- **Waiting on:** Vecvec (assigned 2026-11-25; review, and decide between [#9645](https://github.com/gfx-rs/wgpu/issues/9645) and this PR). jtbirdsell has not answered acoliver's offer on [#9645](https://github.com/gfx-rs/wgpu/issues/9645) (2026-11-20).
- **Last activity:** 2026-11-25, ErichDonGubler assigned Vecvec. On 2026-11-22 matthargett reported on [#10289](https://github.com/gfx-rs/wgpu/issues/10289): on an A14, trunk with the tests failed `blas_and_tlas_in_same_command_buffer` in 4 of 24 launches (always iteration 0); the stack failed 0 of 24, and 0 of 21 on an A18 Pro.
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** red. `Test Mac aarch64` fails in `poll::wait_on_submission_with_timeout` (`tests/tests/wgpu-gpu/poll.rs:262`). This is the known flake on the Metal paravirtual runner. [#11015](https://github.com/gfx-rs/wgpu/issues/11015) (merged 2026-11-20) fixes it and is not in this PR's base `e801fa21`. Infrastructure, not this PR. The three `issue_9215` tests run and pass on Vulkan llvmpipe; on Metal CI they report "Unsupported: Features".
- **Summary:** Fixes [#9215](https://github.com/gfx-rs/wgpu/issues/9215) for builds in one hal command buffer: a TLAS build could read a BLAS that was still building, and a compacted-size read could run before its build. The first commit is jtbirdsell's [#9645](https://github.com/gfx-rs/wgpu/issues/9645) commit (the code is the same; only an import line and the CHANGELOG line differ). The second commit adds three GPU regression tests (`blas_and_tlas_in_same_command_buffer`, `first_build_after_compute_upload`, `compact_size_read_after_build`), a doc comment fix in `wgpu-hal/src/metal/mod.rs` and a CHANGELOG entry. The diff is 8 files, +496/-5, of which the hal change is about 70 lines. The head is `da517b40`, the same commits as on 2026-11-20.
- **Findings:**
  1. [medium] "Fixes [#9215](https://github.com/gfx-rs/wgpu/issues/9215)" closes the issue, but builds in different hal command buffers stay unordered: separate submissions, separate `CommandEncoder`s, or a compute or render pass (or a deferred query resolve) between the BLAS and TLAS builds. wgpu-core opens a new hal command buffer for each pass (`wgpu-core/src/command/mod.rs` `open_pass`), and the hal clears the pending wait at `end_encoding`. The description and the CHANGELOG entry say this. Use "Part of [#9215](https://github.com/gfx-rs/wgpu/issues/9215)" or open a follow-up issue for the cross-command-buffer case. From code.
  2. [medium] Vecvec's race from [#9645](https://github.com/gfx-rs/wgpu/issues/9645): the description says that no race exists inside the encoder split and that Vecvec's phone repro is the separate-command-buffer case. I read the split path and agree for one command buffer: wgpu-core ends each `build_acceleration_structures` with a barrier (`ray_tracing.rs:509` for TLAS, end of `build_blas`), so each AS encoder ends with `updateFence:` before the next AS encoder waits; no encoder waits on a fence that it updates. matthargett's A14 numbers support the fix for one command buffer. Vecvec did not confirm the reading of his repro. From code.
  3. [medium] Hal or core: `read_acceleration_structure_compact_size` (`wgpu-hal/src/metal/command.rs:2002`) splits the encoder because wgpu-core reads the compacted size directly after the build with no AS barrier (`wgpu-core/src/command/ray_tracing.rs` `build_blas`, about line 1288). On Vulkan, the only barrier there is a buffer transition, not an AS-build barrier, before `cmd_write_acceleration_structures_properties`. A barrier in wgpu-core would cover all backends; the hal workaround covers only Metal. Not a blocker for this PR; decide if a core follow-up is wanted. From code.
  4. [low] The PR title says "with a seeded fence". The PR has no seeded fence. The fence is per hal encoder and is created when first needed.
  5. [low] The author asks for "Squash". A squash makes one author for jtbirdsell's commit and acoliver's tests. A rebase merge keeps jtbirdsell as the author of the fix.
  6. [low] `place_acceleration_structure_barrier` ignores the barrier usage and splits each time. The comment explains why. Ordering from AS builds to later passes that use the TLAS depends on Metal's hazard tracking (as in [#9645](https://github.com/gfx-rs/wgpu/issues/9645)).
  7. [low] `split_acceleration_structure_builder` calls `newFence().unwrap()`, which panics if the allocation fails.
  8. [low] `compact_size_read_after_build` passes on unfixed trunk (the test comment says this). It is coverage only, not a reproduction.
- **Overlap with [#9645](https://github.com/gfx-rs/wgpu/issues/9645):** [#9645](https://github.com/gfx-rs/wgpu/issues/9645) (jtbirdsell, has conflicts, CI on a June base) has the same hal change as this PR's first commit. This PR adds the tests and is rebased on trunk. Land one of the two, not both; this PR is the form to land. [#11170](https://github.com/gfx-rs/wgpu/issues/11170) marks its new ray query test as flaky on Metal because of [#9215](https://github.com/gfx-rs/wgpu/issues/9215); that test builds the BLAS and TLAS in one `build_acceleration_structures` call, which is the case this PR fixes.
- **Agent disclosure:** both boxes are checked ("automatically created by an Agent", "description was automatically written by an Agent"). LLM Use: agents did the rebuild, the tests and the Metal ordering research under the author's direction; the author reviewed the results and ran an independent agent review; the author edited the description. "I self-reviewed and fully understand this PR" is checked.
- **To land:** rebase onto trunk (picks up [#11015](https://github.com/gfx-rs/wgpu/issues/11015) for the flaky Mac job). Change "Fixes [#9215](https://github.com/gfx-rs/wgpu/issues/9215)" to "Part of [#9215](https://github.com/gfx-rs/wgpu/issues/9215)" or file a follow-up issue. Fix the title. Review by Vecvec. Merge with rebase to keep jtbirdsell's authorship. Close [#9645](https://github.com/gfx-rs/wgpu/issues/9645).
- **Move-along action:** ask Vecvec to review and to confirm whether his phone race is the separate-command-buffer case; then close [#9645](https://github.com/gfx-rs/wgpu/issues/9645) in favour of this PR.
- **Depth:** full (496 lines). No new commits since the review of 2026-11-20; old findings checked against the same head.

#### [#10506](https://github.com/gfx-rs/wgpu/issues/10506): Reduce Metal command-buffer memory for multi-pass encoders ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI 7 cancelled jobs; last update 2026-11-21.
- **Waiting:** 61 days, since 2026-09-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; The design needs a maintainer decision on a new HAL capability and the UB in finding 1 needs a rework, but the gain is memory use on Metal only.
- **Waiting on:** maintainer (no maintainer review yet; inner-daemons is requested; cwfitzgerald and inner-daemons are assigned). The maintainer must approve the design first: the PR adds a new `wgpu_hal::Capabilities::pass_barriers_are_noop` and changes the core pass-encoding structure in wgpu-core, which Firefox uses. The author must also rebase.
- **Last activity:** 2026-11-21, ShaneBreazeale (no association), comment: backport to v30.0.2 on an Apple M4 in a Bevy game; command buffers per frame went from 128 to 29 (with two other experiments), about 24% less CPU per frame. GPU timestamps written at the end of a pass and resolved in the same encoder read back as 0 with coalescing on. The commenter says `resolve_query_set_init::written_timestamp_resolves_to_nonzero` already fails on stock 30.0.x on this M4, and the 4 failing tests of the full suite also fail on stock. Last commit of the author: 2026-11-05.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** incomplete. Most Mac jobs were cancelled at about 19:25 UTC on 2026-11-05 (API Validation/Operation Mac, Other Mac, Clippy MacOS/IOS/VisionOS aarch64, Core MSRV MacOS). The same timestamp shows on [#9679](https://github.com/gfx-rs/wgpu/issues/9679), which suggests a runner-wide cancellation, not a PR failure. "Test Mac aarch64" passed. All other jobs are green. A rerun is necessary.
- **Summary:** When the backend says that barriers and query resets are no-ops (Metal, Noop), and a conservative preflight finds no discarded-texture fixups, no indirect validation and no bundles, render and compute passes append to the current native command buffer. Without this, each pass gets its own command buffer plus a pre-pass buffer. The PR reports that this cuts about 2.3 MiB of driver memory per pass (a 97% footprint reduction in the 800-pass repro) and removes the 4096-pass limit.
- **Findings:**
  1. [high, from code] `wgpu-core/src/command/render.rs:2305` and `:2803` In append mode, `transit.encode_deferred_multi_draws()` runs after the pass in the same MTLCommandBuffer. This breaks the HAL contract from [#9640](https://github.com/gfx-rs/wgpu/issues/9640), which is already in trunk: the deferred work must go in a command buffer that executes before the pass. The preflight splits `DrawIndirect` and `MultiDrawIndirectCount` only when `device.indirect_validation.is_some()`. With `InstanceFlags::VALIDATION_INDIRECT_CALL` cleared (safe API or `WGPU_VALIDATION_INDIRECT_CALL=0`), a `multi_draw_indirect` of 512 or more draws (the trunk ICB path) runs an ICB that has not been generated yet (new ICB: undefined contents; pooled ICB: old commands with baked index-buffer addresses that can point to freed buffers). This is undefined behavior with valid input, reachable through a safe API. Draw, indexed and mesh variants are all affected. [#9679](https://github.com/gfx-rs/wgpu/issues/9679) adds more deferred work, which makes this worse. Fix: always split on `DrawIndirect { count > 1 }` and `MultiDrawIndirectCount`, or ask the HAL whether deferred multi-draws are pending. Add a test that clears `VALIDATION_INDIRECT_CALL`. This is a blocker for this design.
  2. [medium, from code] `wgpu-core/src/command/render.rs:2754`, `wgpu-core/src/command/compute.rs:907` `assert!(!append || pending_discard_init_fixups.is_empty())` panics in wgpu-core if the preflight and the real init tracking ever disagree, and both depend on untrusted input. I traced attachments, bind groups and bundles and found no input that fires it. But the invariant depends on two code paths that must stay in sync. A non-panicking fallback is safer, for example a forced split, or at least a `debug_assert`.
  3. [medium] The design adds a new HAL-wide capability, and it weakens the `transition_buffers` contract in `wgpu-hal/src/lib.rs`. The alternative is a Metal-local solution, for example reusing one MTLCommandBuffer across `begin_encoding`/`end_encoding` inside the Metal HAL. That would not touch wgpu-core's pass structure. The maintainer should decide which approach is acceptable before reviewing details.
  4. [medium, from code] `wgpu-hal/src/metal/command.rs:1034-1039`, `:1774-1781` Encoder-level `write_timestamp` goes to `pending_timer_queries`. On trunk, `end_encoding` flushed the queue through a blit. In append mode the buffer stays open, so the next appended pass drains the queue into its own sample-buffer attachments. Risks: more than 4 attachments indexes past Metal's array, and a start-of-vertex sample on a pass with no draws may never be written while `query_set_writes` marks it as written. It is reachable only where both `TIMESTAMP_QUERY` (STAGE_BOUNDARIES) and `TIMESTAMP_QUERY_INSIDE_ENCODERS` are exposed. Fix: flush `pending_timer_queries` when a pass starts in append mode, or split when timestamps are pending.
  5. [low] `CHANGELOG.md` The entry says that passes with indirect draws split only "with indirect validation enabled". This documents the bug in finding 1.
  6. [low, unknown] The same-buffer counter resolve (`MTLCounterSampleBuffer` is not an `MTLResource`, so hazard tracking does not order `resolveCounters` after the sampling encoder) has the shape of the failing `written_timestamp_resolves_to_nonzero`. The comment of 2026-11-21 reports that the test fails on stock 30.0.x on an M4. This supports the author's claim that the failure is older than this PR, and that coalescing puts more passes into it. A clean trunk run on the same machine is still not on the PR.
  7. [low, unknown] A BLAS build to ray query now has only an encoder boundary between them, not a command-buffer boundary (BLASes are made resident with a residency set, so Metal does not hazard-track them). Ask the author to run the ray-query tests on Apple silicon, or to split after AS builds.
  8. [low] `tests/tests/wgpu-gpu/pass_coalescing.rs` has 3 tests. None covers multi-draw indirect, indirect validation off, timestamps, queries or AS builds. The description has a truncated sentence ("I have some adjustments in").
- **To land:** always split for multi-draw indirect and count draws (or query the HAL for pending deferred work) and add a test with indirect validation off. Flush pending encoder timestamps before an appended pass. Replace the asserts with a safe fallback. Get maintainer sign-off on the HAL-capability approach. Rebase. Rerun the cancelled Mac CI. Get author confirmation on the ray-query ordering.
- **Move-along action:** decide the design question (new HAL capability or Metal-local solution), and tell the author that finding 1 is a blocker. The author has not answered anything since 2026-11-05.
- **Depth:** targeted. The wgpu-core preflight, the transit/append logic and the HAL capability were read in full on 2026-11-06. The tests were skimmed. Not every query-resolve or TLAS path was checked for ordering assumptions. Not re-reviewed on 2026-11-30 (no new code).

#### [#10725](https://github.com/gfx-rs/wgpu/issues/10725): fix(metal): Probe MSL support and add version controls ([@ITJamie](https://github.com/ITJamie))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (author replied after the last review contact). Last review contact: 2026-11-16, andyleiserson, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; It needs a design decision on probing and new public API, a rework and a rebase, and it helps unsupported-macOS setups (OCLP) only.
- **Waiting on:** maintainers. andyleiserson (assigned) has not said what the maintainers meeting of 2026-11-18 decided. The author (ITJamie) asked him on 2026-11-27. Then the author must rework the PR (opt-in probing, fewer knobs, rebase).
- **Last activity:** 2026-11-27, ITJamie (author), comment: asks andyleiserson how the discussion went in the maintainers meeting. The last maintainer activity was 2026-11-16, andyleiserson, who proposed opt-in probing: probe only if the OCLP plist exists or `WGPU_METAL_PROBE_MSL_VERSION` is set, remove the maximum-version setting, and keep `WGPU_METAL_MSL_VERSION`. No answer to the question of 2026-11-27 yet.
- **Approvals:** none
- **CI:** green; has conflicts (confirmed with `git merge-tree` on 2026-11-20: `CHANGELOG.md`, `docs/testing.md`, `wgpu-hal/src/metal/adapter.rs`, `wgpu-hal/src/metal/mod.rs`).
- **Summary:** At adapter enumeration, compiles a tiny kernel for each MSL version from the OS maximum downward and selects the first that compiles. Adds `wgt::MetalBackendOptions { msl_version, max_msl_version }` and the env vars `WGPU_METAL_MSL_VERSION`/`WGPU_METAL_MAX_MSL`. Gates several features on the selected MSL version. Adapters with no compiling version are excluded.
- **Findings:**
  1. [high] `wgpu-hal/src/metal/mod.rs` `expose` probes for every Metal user (opt-out). Andy asked for opt-in. osimon9's 1.6 ms measurement on one OCLP machine suggests that the cost is small. There is no measurement on stock hardware.
  2. [high] `wgpu-hal/src/metal/adapter.rs` `features()` adds new MSL gates that can remove features on supported macOS versions (`SHADER_PER_VERTEX` at 4.0, `SHADER_BARYCENTRICS` 2.2 to 2.3, and others). No rationale is given.
  3. [medium] Process: agent-authored. The description says contributor review and an author-written description are pending, but the PR is not a draft.
  4. [medium] New public API surface (`MetalShadingLanguageVersion`, `MetalBackendOptions`, `BackendOptions::metal`, two env vars). Andy asks whether it is needed.
  5. [low] `CHANGELOG.md` entries have no "By @..." attribution. Merge conflicts.
- **To land:** Andy states the decision on opt-in probing and the version knobs. Then the author makes probing opt-in, removes or justifies the knobs, moves the feature-gate changes to a separate PR, writes the description, and rebases.
- **Move-along action:** tell the author (or ask andyleiserson to tell the author) the result of the maintainers meeting of 2026-11-18. The proposal of 2026-11-16 also answers part of [#10731](https://github.com/gfx-rs/wgpu/issues/10731) and [#10743](https://github.com/gfx-rs/wgpu/issues/10743).
- **Depth:** status only (conversation changed; code not re-reviewed)

#### [#10731](https://github.com/gfx-rs/wgpu/issues/10731): fix(metal): Work around legacy Intel compute compiler failures ([@ITJamie](https://github.com/ITJamie))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-10-27.
- **Waiting:** 35 days, since 2026-10-26 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; It needs a scope decision; it helps only unsupported OCLP Macs.
- **Waiting on:** maintainer (andyleiserson is assigned and has not reviewed).
- **Last activity:** 2026-10-28, ITJamie, merged trunk into the branch. 9 days ago. No human comments.
- **Approvals:** none
- **CI:** green
- **Summary:** On Intel adapters, probes at adapter creation whether `[[max_total_threads_per_threadgroup]]` breaks pipeline creation. If it does, naga omits the attribute and hal sets `maxTotalThreadsPerThreadgroup` on the descriptor instead. On all Intel adapters, top-level runtime-sized storage arrays are emitted as `T*` instead of `T(&)[]`. Adds two `naga::back::msl::Options` fields.
- **Findings:**
  1. [high] `wgpu-hal/src/metal/adapter.rs` `PrivateDisabilities::new`: `use_runtime_array_pointers: is_intel` changes shader codegen for every Intel Mac, including stock macOS. The description says the failure was reproduced only on OCLP. This needs a probe or a much narrower condition, and a naga reviewer must confirm that pointer emission keeps the bounds-check and `arrayLength` semantics in all paths (only top-level arrays are handled; structs with a trailing runtime array are not).
  2. [high] `broken_workgroup_size_attribute` compiles and creates a pipeline at every adapter enumeration on every Intel Mac. [#10743](https://github.com/gfx-rs/wgpu/issues/10743) measures about 30 s for each rejected probe on OCLP. Without [#10743](https://github.com/gfx-rs/wgpu/issues/10743), this PR makes enumeration on affected machines very slow. A lazy probe on the first compute pipeline creation would avoid the cost for most users.
  3. [medium] `naga/src/back/msl/mod.rs`: new public `Options` fields (`emit_workgroup_size_attribute`, `use_runtime_array_pointers`). This is a naga API change with no naga CHANGELOG entry and no doc on the hal `PrivateDisabilities` fields.
  4. [medium] Agent-authored: "Contributor review and a contributor-written final description are pending." The workaround targets unsupported (OCLP/Hackintosh) systems. Decide whether wgpu wants to carry naga codegen variants for these.
  5. [low] `CHANGELOG.md` has an extra blank line, and the entry text says "related to [#5827](https://github.com/gfx-rs/wgpu/issues/5827)" instead of a PR link.
- **To land:** scope the pointer codegen to affected systems (probe-gated). Make the probe lazy or cache it (fold [#10743](https://github.com/gfx-rs/wgpu/issues/10743) in). Get a naga owner review. Update the naga changelog. Get a contributor-written description.
- **Move-along action:** decide whether wgpu supports OCLP-only Intel compiler workarounds in naga/hal at all. If not, close [#10731](https://github.com/gfx-rs/wgpu/issues/10731) and [#10743](https://github.com/gfx-rs/wgpu/issues/10743) with that reason. If yes, ping andyleiserson to review, with the scoping notes above.
- **Depth:** full for hal and naga writer changes. Skimmed the GPU regression test and the snapshot.

#### [#10743](https://github.com/gfx-rs/wgpu/issues/10743): fix(metal): Cache Intel workgroup-size compiler probes ([@ITJamie](https://github.com/ITJamie))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-10-27.
- **Waiting:** 35 days, since 2026-10-26 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a lot of work (blocked on [#10731](https://github.com/gfx-rs/wgpu/issues/10731))
- **Release:** effort high; importance low; It needs a scope decision; it helps only unsupported OCLP Macs.
- **Waiting on:** [#10731](https://github.com/gfx-rs/wgpu/issues/10731) (it stacks on it). Then maintainer (andyleiserson is assigned).
- **Last activity:** 2026-10-28, ITJamie, merged trunk into the branch. 9 days ago. No human comments.
- **Approvals:** none
- **CI:** green
- **Summary:** Adds a process-global cache, keyed by `registryID` and MSL version, for the [#10731](https://github.com/gfx-rs/wgpu/issues/10731) Intel workgroup probe result, so that repeated enumeration skips the 30 s probe. Fixes [#10742](https://github.com/gfx-rs/wgpu/issues/10742).
- **Findings:**
  1. [medium] It exists only to fix a cost that [#10731](https://github.com/gfx-rs/wgpu/issues/10731) introduces. It should be folded into [#10731](https://github.com/gfx-rs/wgpu/issues/10731), or replaced by a lazy per-device probe. A separate PR for a self-inflicted regression adds review overhead.
  2. [low] `wgpu-hal/src/metal/adapter.rs`: the first enumeration still pays the full probe cost. The global `static OnceCell` cache never clears. That is acceptable for its size, but it hides driver updates within a process.
  3. [low] `CHANGELOG.md`: the PR adds a new `#### Metal` heading at line ~317, probably in the wrong release section.
  4. [low] The branch contains the [#10731](https://github.com/gfx-rs/wgpu/issues/10731) commit `6cc39f8e`. It must be rebased after [#10731](https://github.com/gfx-rs/wgpu/issues/10731) lands.
- **Overlap and landing order:** [#10725](https://github.com/gfx-rs/wgpu/issues/10725) and [#10731](https://github.com/gfx-rs/wgpu/issues/10731) are independent on trunk, but both edit `wgpu-hal/src/metal/adapter.rs` (the import list, `CapabilitiesQuery`/`PrivateDisabilities::new`) and will have textual conflicts. [#10731](https://github.com/gfx-rs/wgpu/issues/10731) reads `private_caps.msl_version`, which [#10725](https://github.com/gfx-rs/wgpu/issues/10725) changes to the probed version, so on OCLP the two work together. Order: [#10725](https://github.com/gfx-rs/wgpu/issues/10725) (if accepted in an opt-in form) -> [#10731](https://github.com/gfx-rs/wgpu/issues/10731) -> [#10743](https://github.com/gfx-rs/wgpu/issues/10743), or squash [#10743](https://github.com/gfx-rs/wgpu/issues/10743) into [#10731](https://github.com/gfx-rs/wgpu/issues/10731). [#10743](https://github.com/gfx-rs/wgpu/issues/10743) cannot land before [#10731](https://github.com/gfx-rs/wgpu/issues/10731).
- **To land:** [#10731](https://github.com/gfx-rs/wgpu/issues/10731) lands first. Then squash this PR into it, or rebase it.
- **Move-along action:** ask the author to fold [#10743](https://github.com/gfx-rs/wgpu/issues/10743) into [#10731](https://github.com/gfx-rs/wgpu/issues/10731) (same decision gate as [#10731](https://github.com/gfx-rs/wgpu/issues/10731)).
- **Depth:** full for the cache commit.

#### [#10860](https://github.com/gfx-rs/wgpu/issues/10860): fix(metal): select modern shader language profiles on watchOS ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-16.
- **Waiting:** 14 days, since 2026-11-16 (author pushed after the last review contact). Last review contact: 2026-11-16, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs a rebase onto the merged adapter change; watchOS is a niche platform.
- **Waiting on:** author (rebase, and the per-check version comments that inner-daemons asked for and that the author promised on 2026-11-16). Then a member review.
- **Last activity:** 2026-11-16, matthargett, pushed two commits that raise four watchOS floors to 11.0, after a discussion with inner-daemons about watchOS support.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`. inner-daemons left a non-blocking `COMMENTED` review on 2026-11-14.
- **CI:** no CI runs on the head `febb88519`. Only the Mergify checks and "Summary" ran. The merge conflict probably stops the `pull_request` workflows.
- **Summary:** Adds `watchos` keys to the Metal adapter `available!` checks. watchOS 26/11/10 select MSL 4.0/3.2/3.1. The GPU family, read-write texture tier, counter sampling and argument buffer checks run on watchOS 11+, and fragment read-write storage on watchOS 10+. Indirect draw/dispatch (`INDIRECT_EXECUTION`) and base vertex/first instance are on for Apple5+ watch GPUs on watchOS 11+. The render ICB probe floor goes from watchOS 6 to 11, and the probe is skipped on 32-bit watchOS. CHANGELOG entry added.
- **Findings:**
  1. [medium] `wgpu-hal/src/metal/adapter.rs:896-898`, `:931`, `:939` `watchos_indirect_drawing` sets `indirect_draw_dispatch`, which turns on indirect draws and indirect dispatch. It also sets `base_vertex_first_instance_drawing`. The evidence in the description covers indirect draws only (S8 on watchOS 11.6.2, Series 10 on watchOS 27.2). There is no evidence for indirect dispatch or base vertex/first instance. Not fixed.
  2. [medium] Conflict with trunk in `wgpu-hal/src/metal/adapter.rs` near `:861`. [#10927](https://github.com/gfx-rs/wgpu/issues/10927) (merged 2026-11-14) moved the probe exclusions into `render_icb_probe_allowed()`. The 32-bit watchOS skip must move into that function on rebase.
  3. [low] inner-daemons asked for a comment at each check that says which watchOS version was tested. The new commits only change the numbers. No comment says what was tested. The floors are mixed: `family_check`, read-write texture, counter sampling and argument buffers use 11.0; MSL 3.1 (`:810-816`) and `fragment_rw_storage` (`:911-917`) keep 10.0. The description still says all capability checks run on watchOS 10 and later.
  4. [low] `wgpu-hal/src/metal/adapter.rs:863` The 32-bit watchOS probe skip has no log or evidence. It covers all `arm64_32` watches (S4 to S8), including the S8 that is the indirect-drawing floor.
  5. [low] No CI builds or runs watchOS. No test.
  6. [low] The description has no "LLM Use?" section and no checklist, so there are no agent-disclosure boxes.
  7. [low, process] inner-daemons asked on 2026-11-16 to move the watchOS support policy (App Store rule 2.5.1, best-effort support, in-repo docs) to an issue. No issue exists yet in the PR thread.
- **To land:** rebase onto [#10927](https://github.com/gfx-rs/wgpu/issues/10927); add evidence for indirect dispatch and base vertex/first instance on Apple5 watchOS 11, or limit the change to draws; add the version comments; update the description; get CI to run. Not likely before the release unless the author rebases this week.
- **Move-along action:** ask the author to rebase and to answer the indirect-dispatch evidence question. Decide if the watchOS policy issue blocks this PR (inner-daemons said it does not).
- **Depth:** full (re-review of the full diff and of the two new commits)

#### [#10875](https://github.com/gfx-rs/wgpu/issues/10875): metal: Lose the device when a command buffer fails ([@lexoliu](https://github.com/lexoliu))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (author pushed after the last review contact). Last review contact: 2026-11-13, andyleiserson, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; It stacks on [#11169](https://github.com/gfx-rs/wgpu/issues/11169), it needs a maintainer decision on the iOS background error, and it changes device-loss behavior in wgpu-core for all backends, while it fixes a Metal-only reporting bug (GPU errors reported as success).
- **Waiting on:** maintainer. andyleiserson (assigned) for a review, and for an answer to lexoliu's reply of 2026-11-29. inner-daemons is a requested reviewer. The iOS decision in finding 1 is open. Then a rebase.
- **Last activity:** 2026-11-29, lexoliu, moved the wgpu-core change to [#11169](https://github.com/gfx-rs/wgpu/issues/11169), merged it into this branch, and answered andyleiserson's questions of 2026-11-13 about `release_gpu_resources`, [#9579](https://github.com/gfx-rs/wgpu/issues/9579) and [#9278](https://github.com/gfx-rs/wgpu/issues/9278).
- **Approvals:** none
- **CI:** green
- **Summary:** On Metal, a command buffer that ends with `MTLCommandBufferStatus::Error` (GPU watchdog, out of memory) was reported as a successful completion. The PR attaches a completed handler to every command buffer of a submission, internal wait and signal buffers included. A `FenceState` counts the running buffers of each submission. The fence advances only when all of them finish, and any error marks the fence lost, so `get_fence_value` and `wait` return `DeviceError::Lost`. A failed present makes the next submit return `Lost`, and a failed `wait_for_idle` returns `Lost`. The wgpu-core part is [#11169](https://github.com/gfx-rs/wgpu/issues/11169) (commit `84b7bcf7f`): when the hal reports loss during `Device::maintain`, wgpu-core loses the device, fires pending `on_submitted_work_done` callbacks, fails pending maps and BLAS compaction read-backs, and returns `Ok`. Fixes [#9545](https://github.com/gfx-rs/wgpu/issues/9545).
- **Findings:**
  1. [medium] `wgpu-hal/src/metal/mod.rs:1399-1415` Every Metal error code is treated as device loss. This includes the iOS error for work submitted while the app is in the background. On trunk such a frame is dropped silently. With this PR, an iOS app that submits during a background transition loses its device. The author follows Dawn and asks the maintainer to decide. From code; not run.
  2. [medium] This PR contains [#11169](https://github.com/gfx-rs/wgpu/issues/11169) and must land after it (the description says "Squash (once [#11169](https://github.com/gfx-rs/wgpu/issues/11169) lands)"). [#11169](https://github.com/gfx-rs/wgpu/issues/11169) adds a 570-line test module to `wgpu-core/src/device/resource.rs` with a fake hal device that implements every `DynDevice` method. Review that maintenance cost in [#11169](https://github.com/gfx-rs/wgpu/issues/11169).
  3. [low] `wgpu-core/src/device/resource.rs` ([#11169](https://github.com/gfx-rs/wgpu/issues/11169)) After a loss, in-flight submissions stay tracked, and their resources are freed only when the queue drops. `poll(wait_indefinitely())` returns `WaitSucceeded`, but the queue never reports empty. A user loop that polls until `QueueEmpty` spins forever on a lost device. The doc comment says this; the CHANGELOG does not.
  4. [low] `wgpu-core/src/device/resource.rs` ([#11169](https://github.com/gfx-rs/wgpu/issues/11169)) `lose` now returns early when the device is already invalid, so a loss after `Device::destroy` keeps the `Destroyed` reason. [#11169](https://github.com/gfx-rs/wgpu/issues/11169) has a unit test for this.
  5. [low] `wgpu-hal/src/metal/mod.rs:1384, 1389` `expect("submission is not in flight")` runs inside an Objective-C completion block, where a panic aborts the process. I found no input that triggers it: each submission entry is pushed before any handler is attached, and it is removed only when its count is 0 (from code).
  6. [low] `tests/tests/wgpu-gpu/poll.rs` The Metal lost path is tested only through the GPU watchdog. If the watchdog does not fire (likely on CI runners), the test takes the "not lost" branch. The wgpu-core path has deterministic unit tests in [#11169](https://github.com/gfx-rs/wgpu/issues/11169).
  7. [low] Process: the agent-disclosure lines are absent. "LLM Use?" says Claude Opus 5.5 implemented the code under the author's direction, and the author reviewed it in full.
- **To land:** land [#11169](https://github.com/gfx-rs/wgpu/issues/11169); decide on finding 1; a review by andyleiserson; a rebase.
- **Move-along action:** Decide whether the iOS background-execution error loses the device, and ask andyleiserson to review [#11169](https://github.com/gfx-rs/wgpu/issues/11169) first.
- **Depth:** full for the Metal HAL and the GPU test; targeted for the wgpu-core part (read the non-test code; skimmed the fake-hal test module, which belongs to [#11169](https://github.com/gfx-rs/wgpu/issues/11169)).

#### [#10890](https://github.com/gfx-rs/wgpu/issues/10890): [deno] Expose chromium-experimental-multi-draw-indirect ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; mergeable; CI red (4 failed); last update 2026-11-18.
- **Waiting:** 12 days, since 2026-11-18 (no author action after the last review contact). Last review contact: 2026-11-18, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; It makes unvalidated count-draw arguments reachable from JS; the validation must land first.
- **Waiting on:** maintainer decision. On 2026-11-18 inner-daemons said that the PR uses Chrome's CTS tests for a Chrome API that wgpu's API does not match (wgpu has a separate count-buffer function), and that the new validation is valuable on its own and could be split out. The count-draw validation question (finding 1) is not answered.
- **Last activity:** 2026-11-18, inner-daemons, comment against using the Chromium experimental feature tests.
- **Approvals:** none
- **CI:** red, infra. "API Validation Mac" and "Other Mac" failed on HTTP 504 tool downloads. "Test Windows x86_64 (attempt 1)" failed in `compile_fail` because the `mach-dxcompiler-rs` build script panicked, and no retry ran. [#9679](https://github.com/gfx-rs/wgpu/issues/9679) has the same failures on the same day. A rerun is necessary. Mergeable.
- **Summary:** The Deno split that cwfitzgerald asked for on [#9679](https://github.com/gfx-rs/wgpu/issues/9679). Exposes `MULTI_DRAW_INDIRECT_COUNT` to JS as `chromium-experimental-multi-draw-indirect`, with `multiDrawIndirect` and `multiDrawIndexedIndirect` (with and without a count buffer). wgpu-core no longer strips this feature under `STRICT_WEBGPU_COMPLIANCE`. The PR also carries the count-buffer offset alignment check and `wgt::INDIRECT_BUFFER_OFFSET_ALIGNMENT` from [#9679](https://github.com/gfx-rs/wgpu/issues/9679). It moves `indirect_multi_draw` from `skip.lst` to `test.lst` and adds validation and Deno integration tests.
- **Findings:**
  1. [high] `wgpu-core/src/instance.rs:1460` and `deno_webgpu/render_pass.rs` This exposes count draws to JS, and wgpu-core does not validate count-draw arguments. `multi_draw_indirect_count` (`wgpu-core/src/command/render.rs`) checks only the feature, usage, alignment and buffer bounds, then calls the hal `draw_*_indirect_count` with no `indirect_validation` branch. Non-count `multi_draw_indirect` goes through indirect validation. Vulkan and DX12 expose the feature on trunk, so this applies today, not only after [#9679](https://github.com/gfx-rs/wgpu/issues/9679). The `STRICT_WEBGPU_COMPLIANCE` change also weakens that flag for every embedder that sets it: the flag no longer means "WebGPU features only". Firefox cannot request the feature (`wgpu-core-remote-types` carries only `FeaturesWebGPU`; I confirmed this). Fix: extend indirect validation to count draws first, or get explicit maintainer sign-off. Reasoned from code; not run.
  2. [medium] `deno_webgpu/render_pass.rs:37-45` When the feature is missing, `require_multi_draw_indirect` reports the error to the device immediately with `device.handle_error` and returns. It does not invalidate the pass or the encoder. So `encoder.finish()` succeeds and the command buffer submits without the draw. A pass command with a missing feature should make the encoder invalid and fail at `finish()`. The new integration test wraps call, `end()` and `finish()` in one error scope, so it cannot detect this. Reasoned from code; not run.
  3. [low] Overlap with [#9679](https://github.com/gfx-rs/wgpu/issues/9679): both PRs add `INDIRECT_BUFFER_OFFSET_ALIGNMENT`, `UnalignedIndirectCountBufferOffset` and the same CHANGELOG line. The CHANGELOG line in this PR links [#9679](https://github.com/gfx-rs/wgpu/issues/9679), not [#10890](https://github.com/gfx-rs/wgpu/issues/10890). There is no CHANGELOG entry for the Deno feature. Whichever lands second must drop the duplicate.
  4. [low] Under strict compliance, the Metal hal in [#9679](https://github.com/gfx-rs/wgpu/issues/9679) removes `MULTI_DRAW_INDIRECT_COUNT` (`wgpu-hal/src/metal/mod.rs:473-478` at [#9679](https://github.com/gfx-rs/wgpu/issues/9679)'s head). The CTS runner sets strict compliance by default. So on Metal, Deno and the CTS never see this feature, and the description's "Depends on [#9679](https://github.com/gfx-rs/wgpu/issues/9679)" is not true for Vulkan/DX12. The integration test already skips Apple targets.
  5. [low] Process: the description says Claude Code cloud did the split. All checklist boxes are ticked. There are no agent-disclosure lines.
- **To land:** decide on finding 1. Record a pass/encoder error instead of an immediate device error (finding 2), and test that `finish()` fails. Fix the CHANGELOG link and add a Deno entry. Rebase after [#9679](https://github.com/gfx-rs/wgpu/issues/9679) to drop the duplicate wgpu-core change. Rerun CI.
- **Move-along action:** decide: split the encoder validation into its own PR and land it, and hold the Deno feature until wgpu's multi-draw API matches the proposal and core validates count draws.
- **Depth:** full

#### [#11168](https://github.com/gfx-rs/wgpu/issues/11168): Fix raytracing NO_DUPLICATE_ANY_HIT_INVOCATION on metal ([@JMS55](https://github.com/JMS55))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (no author action after the last review contact). Last review contact: 2026-11-29, Vecvec, review approved.
- **Verdict:** Land as is
- **Release:** effort low; importance normal; It has two approvals and a 20-line diff, and it fixes a flag that experimental Metal ray tracing ignores.
- **Waiting on:** maintainer (merge; it has a member approval and is not in the merge queue).
- **Last activity:** 2026-11-29, Vecvec (member), approval ("It's strange that objc2 doesn't generate `#[must_use]`s for these functions"). Same day, inner-daemons (collaborator) approved.
- **Approvals:** Vecvec (member), inner-daemons (collaborator). reviewDecision: `APPROVED`.
- **CI:** green (66 success, 2 neutral, 2 skipped).
- **Summary:** Fixes [#11160](https://github.com/gfx-rs/wgpu/issues/11160). `map_acceleration_structure_descriptor` in `wgpu-hal/src/metal/conv.rs` called the getter `allowDuplicateIntersectionFunctionInvocation()` and discarded the result, so `NO_DUPLICATE_ANY_HIT_INVOCATION` had no effect on Metal. The PR calls `setAllowDuplicateIntersectionFunctionInvocation(!no_duplicate_any_hit)` for triangle and AABB geometry, adds a CHANGELOG line, and adds one sentence to the flag's doc in `wgpu-types/src/ray_tracing.rs`: with ray queries the flag limits each primitive to at most one candidate intersection. Not run on Apple hardware. Agent disclosure: "automatically created by an Agent" is checked; the description is by the author ("Claude Code wrote all code. Reviewed by me.").
- **Findings:**
  1. [medium] Same fix as [#10287](https://github.com/gfx-rs/wgpu/issues/10287). Both PRs change the same two hunks of `conv.rs` to the same behavior, and both add a Metal CHANGELOG line at the same position. This PR is smaller, approved, and mergeable; land it first. Then [#10287](https://github.com/gfx-rs/wgpu/issues/10287) must rebase, drop its duplicate-flag change and that part of its CHANGELOG entry, and keep its hal unit test, which tests this fix. If [#10287](https://github.com/gfx-rs/wgpu/issues/10287) lands first, this PR shrinks to the doc sentence; close it or keep only that line. From code.
  2. [low] No test. [#10287](https://github.com/gfx-rs/wgpu/issues/10287) has a hal unit test that asserts `allowDuplicateIntersectionFunctionInvocation()` for both values of the flag; it is a no-op on CI (no ray tracing on the Metal runner).
  3. [low] `wgpu-types/src/ray_tracing.rs:170` The new doc sentence about ray queries is a claim about all backends. I did not check it against the Vulkan, D3D12 or Metal specifications.
- **To land:** merge. It can land before the release.
- **Move-along action:** queue it.
- **Depth:** full (20 lines).

## Vulkan

#### [#10629](https://github.com/gfx-rs/wgpu/issues/10629): Vulkan multi-planar DMA-buf import support ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-15.
- **Waiting:** 46 days, since 2026-10-15 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance low; It has no tests and the author did not say that it is ready.
- **Waiting on:** author (description still says "Testing TBD"; CHANGELOG has `#TODO`), then reviewer inner-daemons (review requested; jimblandy assigned)
- **Last activity:** 2026-11-15, jakobkukla, review comment: a `pub` item in `wgpu-hal/src/vulkan/device.rs:20` is not reachable from outside `wgpu-hal`.
- **Approvals:** none
- **CI:** green; mergeable
- **Summary:** Adds multi-plane DMA-buf import to the Vulkan hal. `texture_from_dmabuf_fd` takes a slice of plane layouts and an `alias` flag. The new `texture_from_dmabuf_fds` imports disjoint images. Adds `ImportTextureError` and replaces `TextureMemory::Dedicated` with `DeviceMemory(Vec<_>)`. For Firefox external textures; fixes [#9801](https://github.com/gfx-rs/wgpu/issues/9801).
- **Findings:**
  1. [medium] No tests. The multi-fd disjoint path is untested even locally.
  2. [low] `wgpu-hal/src/vulkan/device.rs:719-726` The check for `ext::external_memory_dma_buf` and `ext::image_drm_format_modifier` returns `MissingExtension(khr::external_memory_fd::NAME)`, the wrong extension name.
  3. [low] Optional hardening: in the disjoint shared-fd path, bound `allocation_size` by the DMA-buf size. The earlier undersized-allocation concern is refuted for conforming drivers.
  4. [low] `CHANGELOG.md:211` `[#TODO]` link; the checklist is unchecked; the fixup commits ("Windows build fix", "View format fix", "fmt") must be squashed before the rebase-merge (label `merge: rebase`).
  5. [low] The Vulkan 1.1 check covers only the disjoint path. Open question from the author.
- **To land:** add tests (at least single-fd multi-plane and the error paths); fix the CHANGELOG link; squash the fixups; fix the extension name in the error; answer the Vulkan 1.1 question.
- **Move-along action:** ping author (is it ready for review? add the tests).
- **Depth:** status only (confirmed the push is a pure rebase; old findings re-checked at their lines)

#### [#10750](https://github.com/gfx-rs/wgpu/issues/10750): Add opt-in static HDR metadata submission for Vulkan surfaces ([@ecke101](https://github.com/ecke101))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-09.
- **Waiting:** 34 days, since 2026-10-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; It is fully agent-written and the API shape is not acceptable.
- **Waiting on:** maintainer (jimblandy assigned) for the agentic-PR policy and API design decisions; author for the merge conflict.
- **Last activity:** 2026-11-09, ecke101, pushed 2 commits. 4 days.
- **Approvals:** none
- **CI:** green on the 11-09 head; has conflicts (`wgpu-core/src/instance.rs`)
- **Summary:** Adds `wgt::HdrMetadata`, `Features::SURFACE_HDR_METADATA` (bit 16), `Surface::supports_hdr_metadata` and `Surface::set_hdr_metadata`, and new default methods on the `wgpu_hal::Surface` trait. On native Vulkan swapchains the metadata goes through `vkSetHdrMetadataEXT`.
- **Findings:**
  1. [high] Policy: the "LLM Use?" section says "An agent implemented and reviewed the code, executed the checks, and created this PR". Both agent-disclosure boxes are checked. The contributor wrote only the Description paragraph.
  2. [medium] API design (unchanged): `set_hdr_metadata` and `supports_hdr_metadata` return a bare `bool` at all layers (`wgpu/src/api/surface.rs:78`, `:92`; `wgpu-core/src/instance.rs:781`, `:786`; `wgpu-hal/src/lib.rs:714`, `:719`). There is no error type and nothing goes to the error sink. The shape is Vulkan-only and does not consider DX12 or Metal HDR metadata.
  3. [medium] Metadata is not kept across `configure` (unchanged). A failed `set_hdr_metadata` is silent.
  4. [low] No GPU tests. The new unit test covers the four extension combinations of the support predicate.
  5. [low] `wgpu-types/src/features.rs:596` Bit 16 is still free on trunk (trunk has 15 and 17). A trial merge shows no feature-bit collision.
- **To land:** maintainer decision on the agentic-PR policy and the API shape; then rebase, and a real design review.
- **Move-along action:** decide whether to accept a fully agentic PR with this API shape. If not, close it and point the author to a design issue.
- **Depth:** targeted (reviewed the 2 new commits and re-checked the API signatures and feature bit; did not re-review the unchanged code)

#### [#10880](https://github.com/gfx-rs/wgpu/issues/10880): [hal vulkan] Trim command pools to what the last submission used ([@purian23](https://github.com/purian23))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 12 days, since 2026-11-18 (author replied after the last review contact). Last review contact: 2026-11-18, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer. inner-daemons (review requested, assignee) or cwfitzgerald (assignee) must accept the new public `VulkanBackendOptions::command_pool_trim_window` and review the code. Then the author fixes the description, the comment and the self-review box.
- **Last activity:** 2026-11-30, matthargett, comment: retested the rebased head on Adreno 5xx and Mali (both Vulkan 1.1); memory use goes down and the CTS passes. On the same day, purian23 rebased onto trunk and put the field in the `VulkanBackendOptions` from [#8388](https://github.com/gfx-rs/wgpu/issues/8388) (head `720ca2190`).
- **Approvals:** matthargett (2026-11-21, contributor, no write access; he suggests window 64). GitHub says `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green
- **Summary:** wgpu-core pools hal command encoders for the life of the device, and a Vulkan encoder keeps every command buffer it allocated. Mesa returns that memory only on `vkTrimCommandPool`. In `reset_all`, the encoder records the fewest unused command buffers at any reset over a window of resets. At the end of the window it frees that many and trims the pool (core 1.1, or `VK_KHR_maintenance1` on 1.0). `ALLOCATION_GRANULARITY` goes from 16 to 1. The window is the new public field `VulkanBackendOptions::command_pool_trim_window` (`NonZeroU32`, default 64, environment variable `WGPU_VULKAN_COMMAND_POOL_TRIM_WINDOW`). `wgpu_hal::vulkan::Instance::from_raw` gets one more argument. The default 64 comes from matthargett's Quest 1 measurements: window 16 still churns when a heavy frame comes every 30th frame (p99 about 8 ms); 64 matches trunk CPU time and still frees the memory after a spike.
- **Findings:**
  1. [medium, design] `wgpu-types/src/backend.rs:761-783` The PR adds public API: a field, an associated constant `DEFAULT_COMMAND_POOL_TRIM_WINDOW`, an environment variable and a `from_raw` argument. The field has good docs and the changelog entry describes it. A maintainer must decide if a backend option is wanted, or if a fixed window of 64 is enough. The reason for the option: encoders reset only when a submission retires, so an idle app never completes a window and keeps its recent peak; `1` lets such apps trim at every reset.
  2. [low] `wgpu-types/src/backend.rs:749,786-851` `VulkanBackendOptions` loses `ConstDefault!`, because `NonZeroU32` has no default. The PR writes the `ConstDefaultHelper` impl, the `const fn default` and the `Default` impl by hand. This is correct, from code. The `CHANGELOG.md` example from [#8388](https://github.com/gfx-rs/wgpu/issues/8388) uses `..Default::default()`, so it still compiles. The new public field breaks struct literals without `..`, which is normal for a release.
  3. [low] `wgpu-hal/src/vulkan/command.rs:242,259-273` The trim logic is correct, from code. `min_unused` is the minimum of `free.len()` at the start of each reset, and `free` only grows during a reset, so `free.len() - unused` does not underflow. All buffers in `free` were just reset by `reset_command_pool`, so it does not matter which ones are freed. The old alternating-size churn problem is fixed: `min_unused` is 0 in a window where any encoding drew a new buffer.
  4. [low] `wgpu-hal/src/vulkan/command.rs:255-258` The comment "Keep only what this encoding used" does not match the windowed code. The code keeps what the busiest encoding in the window used.
  5. [low] `wgpu-hal/src/vulkan/adapter.rs:2898` The `maintenance1` function table loads when `device_api_version < 1.1`. This matches the required-extension condition (`adapter.rs:1365-1368`) and the adapter filter (`adapter.rs:2579-2580`). Correct.
  6. [low] `CHANGELOG.md:399` The entry is under Bug Fixes > Vulkan. It also announces a new option and a `from_raw` signature change; the maintainer may want part of it under Added/New Features or Changes.
  7. [low] No test. A test needs a driver allocation counter; matthargett gives measurements on the Quest 1 and an app check on Adreno 5xx and Mali.
  8. [low] PR template: "I self-reviewed and fully understand this PR" is not checked. "LLM Use?" says Claude helped to find the cause and write the patch, and the author reviewed and tested it. There are no agent-disclosure boxes. The description is stale: it describes a trim after each reset with no window and no option.
- **To land:** a maintainer accepts the backend option (or asks for a fixed window); a member approves; the author fixes the comment and the description and checks the self-review box.
- **Release:** effort medium; importance normal; The code is small and tested on three drivers but needs one API decision, and it fixes memory that stays held on Mesa, not a crash.
- **Move-along action:** inner-daemons or cwfitzgerald says on the thread if `command_pool_trim_window` is acceptable public API.
- **Depth:** full

#### [#10979](https://github.com/gfx-rs/wgpu/issues/10979): Fix running debug builds, GPU tests and the CTS on Oculus Quest 1 (Adreno 540) ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-20
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 12 days, since 2026-11-18 (author replied after the last review contact). Last review contact: 2026-11-18, inner-daemons, review commented.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs an answer from a reviewer and an agent-policy decision; Quest 1 is a niche platform.
- **Waiting on:** maintainer. inner-daemons must say if the version gate answers the OOM-test concern (no new review request on GitHub). A member must review the `deno_webgpu` timestamp line. The maintainer must decide on agent authorship. Then the author updates the description.
- **Last activity:** 2026-11-20 (UTC), matthargett, merged trunk (head `2e74d9c28`). On 2026-11-19 he pushed "Skip OOM tests on Vulkan drivers older than 1.2".
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Found while running the CTS and GPU tests on an Oculus Quest 1. The net diff has three parts. (1) hal Vulkan: if `vkCreateInstance` returns `VK_ERROR_EXTENSION_NOT_PRESENT` and `VK_EXT_debug_utils` was requested, create the instance again without it. (2) Tests: the six OOM GPU tests need Vulkan 1.2 or higher. The test harness and `wgpu-info` record the driver's Vulkan API version in the adapter report for this. (3) `deno_webgpu`: set `InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION`, so timestamps are in nanoseconds. Changelog entries for (1) and (3).
- **Findings:**
  1. [low] `tests/src/params.rs:179-188`, `tests/tests/wgpu-gpu/oom.rs` The OOM tests that return early and report a pass are gone. The harness marks them as unsupported ("Vulkan API Version") in the test name, the same as other skips (`tests/src/run.rs:59-63`). This answers the "looks like a pass" part of inner-daemons' concern. The new gate is not the real cause: Vulkan predicts OOM only with `VK_EXT_memory_budget` (`wgpu-hal/src/vulkan/device.rs:892-898`), and the API version is a proxy for it. A 1.2+ driver without the extension still runs the tests until memory runs out (the same as trunk). A 1.1 driver with the extension loses the tests. The comment at `oom.rs:31-32` does not say why 1.2 was chosen. inner-daemons asked for a per-device skip. A maintainer must accept the version proxy.
  2. [low] `tests/src/report.rs:74-108` and `wgpu-info/src/report.rs:77-111` hold the same 40-line `vulkan_api_version` helper. The JSON field has `serde(default)`, so older `.gpuconfig` files still load. Builds on macOS work because the workspace `wgpu` dependency enables `vulkan-portability`.
  3. [low] `wgpu-hal/src/vulkan/instance.rs:997-1071` The retry is correct, from code: each pass pushes the debug-utils create info and the validation features onto a new copy of the caller's `create_info`, so the retry does not chain the removed messenger. `debug_utils` and `extensions` are both cleared, so `from_raw` sees no debug utils. If a `CreateInstanceCallback` adds a different missing extension, the code retries once without debug utils and logs a misleading warning before the real error. The comment says `InstanceFlags::DEBUG`, as inner-daemons asked.
  4. [low] The V8 external-memory commit `0f8de6bb8` is still in the branch history, but the trunk merge replaced it with the merged [#10802](https://github.com/gfx-rs/wgpu/issues/10802) (by Sam), so it is not in the net diff. The description is stale: item 2 describes the removed `VK_EXT_memory_budget` check, and item 4 and the 160 x 16 MB measurement describe code that is not in the PR. "Squash or Rebase?" says rebase, but a rebase would put `0f8de6bb8` and the merge that undoes it on trunk. Squash, or the author removes the commit.
  5. [low] The `deno_webgpu` change is Deno-specific, as the project rules require: it is an embedder choice when `deno_webgpu` creates its own instance (`deno_webgpu/lib.rs:197-199`).
  6. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked. "The description was automatically written by an Agent" is not checked, but "LLM Use?" says Claude Mythos wrote the code, ran the checks and drafted the description and commit messages. The author says they read, edited and verified on the device. "I self-reviewed and fully understand this PR" is checked. A maintainer must decide if this is within the policy on agentic PRs.
- **To land:** inner-daemons or a member accepts the Vulkan 1.2 gate; a member reviews the `deno_webgpu` line; decide on agent authorship; author updates the description and drops `0f8de6bb8` (or squash at merge). Can land before the release: the remaining diff is small.
- **Move-along action:** ask inner-daemons on the OOM thread if the 1.2 gate is acceptable, and ask the author to fix the description.
- **Depth:** targeted (reviewed commit `384825697` and the net diff against trunk; the hal retry logic has no new commits and was not reviewed again)

#### [#10985](https://github.com/gfx-rs/wgpu/issues/10985): [v30] Fix crash on older Vulkan drivers when `poolSizeCount == 0` (backport of [#10124](https://github.com/gfx-rs/wgpu/issues/10124)) ([@tomasmach](https://github.com/tomasmach))
- **Reviewed:** 2026-11-20
- **State (2026-11-30):** ready; mergeable; CI red (1 failed); last update 2026-11-24.
- **Waiting:** 12 days, since 2026-11-18 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Waiting on:** cwfitzgerald (assignee). He must decide on a v30.0.3, approve, and fix the `libtest-mimic` fork rev that breaks the v30 MSRV job.
- **Last activity:** 2026-11-24, jjjsood (not a member), comment: the same crash on Intel UHD 620 with wgpu 30.0.2. The driver corrupts the heap in `vkCreateDescriptorPool` with `poolSizeCount 0`, so the crash is sometimes on a different thread. A patched wgpu-hal fixes startup (3 of 3 runs). They ship an app with a patched wgpu-hal and ask if a 30.0.3 is planned. No maintainer reply.
- **Approvals:** none. GitHub shows no review decision for this PR (base `v30`).
- **CI:** red (1 failed): "MSRV Minimal Versions" (run of 2026-11-18). The infrastructure caused it, not the PR. The `v30` `Cargo.toml` (line 335) patches `libtest-mimic` to `cwfitzgerald/libtest-mimic` rev `9979b3c`. The fork has one branch, `master` (`63e4ec13f`), and `9979b3c` is 1 commit ahead of it, so no branch holds it and a git fetch cannot get it. This was checked on 2026-11-30. All v30 PRs and a v30.0.3 release fail this job until cwfitzgerald pushes a branch that holds `9979b3c` to the fork, or `v30` drops the patch.
- **Summary:** Backport of [#10124](https://github.com/gfx-rs/wgpu/issues/10124) (merged on trunk 2026-09-03 as `49afd3e38`) to `v30`. If a descriptor pool would have no pool sizes, add one `SAMPLER` entry, because `poolSizeCount == 0` is valid only since Vulkan 1.3.215 and older drivers crash. The author found it with nine minidumps from Intel HD 610 machines on Windows that crash at device creation with wgpu 30.0.1. Fixes [#9845](https://github.com/gfx-rs/wgpu/issues/9845) for wgpu 30.
- **Findings:**
  1. [low] `wgpu-hal/src/vulkan/descriptor.rs:321-330` The hal hunk is the same as trunk `49afd3e38`. The commit is a `cherry-pick -x` that keeps lucasmerlin as author. The changelog entry is under `## Unreleased` of the `v30` `CHANGELOG.md`. The fix ships in v31 from trunk. A v30.0.3 helps users who cannot upgrade yet; two users of Intel GPUs on Windows reported the crash.
  2. [low] Testing: `cargo check` only. The author's affected user has not reported a result. jjjsood's report gives an independent result: not creating the empty pool fixes startup on Intel UHD 620 with 30.0.2.
  3. [low] PR template: "LLM Use?" says Claude Code read the minidumps, found the cause, applied the change to `v30` and wrote the description under the author's direction. "I self-reviewed and fully understand this PR" is not in the checklist. There are no agent-disclosure boxes.
- **To land:** decide on a v30.0.3; approve; fix the `libtest-mimic` fork rev, or accept the red MSRV job.
- **Release:** effort low; importance normal; The diff is a one-hunk cherry-pick, and v31 has the fix from trunk, so it matters only for a v30.0.3 for users who crash at device creation on older Intel drivers.
- **Move-along action:** push a branch that holds `9979b3c` to `cwfitzgerald/libtest-mimic`, rerun the MSRV job, then approve, merge to `v30`, and answer jjjsood about a 30.0.3.
- **Depth:** full

#### [#10991](https://github.com/gfx-rs/wgpu/issues/10991): [hal vulkan] Work around Adreno 5xx OpArrayLength and indirect dispatch bugs ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 11 days, since 2026-11-19 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** inner-daemons (review requested, assignee; cwfitzgerald is also an assignee). A naga and hal maintainer must accept the design. The maintainer must decide on agent authorship.
- **Last activity:** 2026-11-27, matthargett, rebased onto trunk as one commit (head `56ef56b8a`). No maintainer reply in the conversation.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Two workarounds for Qualcomm's proprietary driver on Adreno 5xx (driver ID `QUALCOMM_PROPRIETARY` and device ID top byte 5), found on the Oculus Quest 1. (1) `OpArrayLength` crashes `vkCmdDispatch` when the layout has a storage buffer that the shader does not use. naga gets `spv::Options::buffer_sizes`, which computes `(size - offset) / stride` from binding sizes in push constants (after any immediates). wgpu-hal gives every pipeline layout the full push-constant range, assigns slots to storage buffers, and pushes the sizes in `set_bind_group`. (2) An indirect dispatch whose arguments an earlier dispatch wrote does not run unless the shader declares `NumWorkgroups`. `spv::WriterFlags::FORCE_NUM_WORKGROUPS` declares it. New naga tests and two GPU tests. The author tested on the device: CTS `arrayLength` goes from 205 crashes to 205 passes. 773 added lines.
- **Findings:**
  1. [medium, design] This is a large driver-specific path in naga's SPIR-V backend (new public `spv::Options::buffer_sizes`, `spv::BufferSizes` and `WriterFlags::FORCE_NUM_WORKGROUPS`), and on these devices every pipeline layout gets a push-constant range of `maxPushConstantsSize`. `Restrict` bounds checks use the computed length, so a wrong or missing size lets untrusted shaders access out of bounds on these devices. I checked these points from code and found no error: the size is the resolved binding size, saturated to `u32::MAX` (`wgpu-hal/src/vulkan/device.rs:2123-2144`); the slot order is the same in `buffer_sizes_layout` and `create_bind_group` (same BGL entry order, same filter, same `take` limit); wgpu-core rebinds from the first incompatible group and on a change of immediate size, so the offsets of groups that are not rebound stay valid; after the indirect-dispatch validation dispatch, wgpu-core pushes the immediates and all bind groups again; `size - offset` does not underflow while wgpu-core's late minimum-binding-size check holds. A naga and a hal maintainer must accept the design.
  2. [low] `wgpu-hal/src/vulkan/mod.rs:619,624` The new workaround bits are `1 << 5` and `1 << 6`, after trunk's `DISABLE_TIMELINE_SEMAPHORES = 1 << 4`. No bit is shared.
  3. [low] `naga/src/back/spv/mod.rs:1171-1184` `BufferSizes` doc: if the immediates leave no room, or the module has more than one immediate variable, naga still emits `OpArrayLength`, and the crash stays on these devices. The doc and the description say this.
  4. [low] `naga/src/back/spv/writer.rs:1591-1614` The `NumWorkgroups` fix applies to every indirect dispatch on these devices, because wgpu-core's indirect validation writes the arguments with a dispatch in the same command buffer. That is why the new GPU test reproduces the bug with CPU-written arguments.
  5. [low] `naga/src/back/spv/mod.rs:1077-1078` `spv::Options` is not `#[non_exhaustive]`, so the new field breaks callers that use a struct literal. The changelog entry is under Vulkan only and does not mention the new naga API.
  6. [low] Tests: the naga tests check codegen, with and without immediates. The two GPU tests run everywhere but use the workaround only on Adreno 5xx, which CI does not have. No GPU test covers a change of pipeline layout or immediates together with sizes.
  7. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked. "The description was automatically written by an Agent" is not checked, but "LLM Use?" says Claude Opus 5.5 found the bugs, wrote the code, ran the tests and drafted the description and commit message. "I self-reviewed and fully understand this PR" is checked. "WebGPU implementations built with wgpu may be affected behaviorally" is not checked, but the workaround changes shader codegen for Firefox on these devices. A maintainer must decide if this is within the policy on agentic PRs.
- **To land:** a naga and a hal maintainer accept the design; the author mentions the naga API in the changelog and corrects the disclosure boxes; decide on agent authorship; a line-by-line member review.
- **Release:** effort high; importance low; It needs a design decision and a full review of 773 lines in naga and hal, and it helps only Adreno 5xx devices such as the Quest 1.
- **Move-along action:** ask inner-daemons (requested reviewer) to say if a push-constant path in naga is acceptable before a line-by-line review.
- **Depth:** full (the earlier head is not on disk, so the full current diff was reviewed again)

#### [#10992](https://github.com/gfx-rs/wgpu/issues/10992): fix(vulkan): don't use timeline semaphores on Imagination's proprietary driver ([@tronical](https://github.com/tronical))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-25.
- **Waiting:** 5 days, since 2026-11-25 (no author action after the last review contact). Last review contact: 2026-11-25, ErichDonGubler, review approved.
- **Verdict:** Land as is
- **Waiting on:** maintainer, to queue it. ErichDonGubler approved; nobody sent it to the merge queue.
- **Last activity:** 2026-11-25, ErichDonGubler, approved (no comment).
- **Approvals:** ErichDonGubler (member, 2026-11-25). GitHub says `APPROVED`.
- **CI:** green
- **Summary:** On TI's AM62P (PowerVR, DDK 25.3), `vkWaitSemaphores` sometimes returns `VK_SUCCESS` while `vkGetSemaphoreCounterValue` still reports a lower value. wgpu-core then turns `PollType::Wait` with no timeout into `PollError::Timeout`. The PR turns off the `timeline_semaphores` private capability for `DriverId::IMAGINATION_PROPRIETARY`, so wgpu uses the binary `FencePool`. Mesa's PowerVR driver has a different driver ID and keeps timeline semaphores. The author tested on the device, with and without [#10677](https://github.com/gfx-rs/wgpu/issues/10677). One commit (`802b8c7ed`, 2026-11-20), rebased onto trunk `87020ced4`; the patch is the same as the one reviewed before.
- **Findings:**
  1. [low] `wgpu-hal/src/vulkan/adapter.rs:2612-2619` The PR adds a driver-ID check to the `timeline_semaphores` expression, next to the VeriSilicon vendor check, and extends the comment for both drivers. It does not use a `Workarounds` bit. Trunk turns off timeline semaphores for Arm Mali with `Workarounds::DISABLE_TIMELINE_SEMAPHORES` (from [#10840](https://github.com/gfx-rs/wgpu/issues/10840)). The two drivers use two patterns for the same result; a maintainer may want one.
  2. [low] The base includes [#10960](https://github.com/gfx-rs/wgpu/issues/10960) (fence race fix on the `FencePool` path), so this PR selects a fixed path.
  3. [low] The analysis agrees with the code: after a successful wait, wgpu-core returns `Timeout` if the fence value it reads is below the target. The change applies to every version of the Imagination proprietary driver, and only DDK 25.3 was tested. The cost is one fence for each submission on these devices.
  4. [low] No test, because the bug needs this driver. The changelog entry is present.
  5. [low] PR template: "I self-reviewed and fully understand this PR" is checked. "LLM Use?" says Claude Fable 5.2 helped to develop and test the fix. There are no agent-disclosure boxes.
- **To land:** send it to the merge queue.
- **Release:** effort low; importance normal; It is approved and 10 lines, and it fixes `Device::poll` failures on Imagination's proprietary driver, a limited but real audience.
- **Move-along action:** queue it (`@mergifyio queue`).
- **Depth:** full

#### [#11000](https://github.com/gfx-rs/wgpu/issues/11000): Return a timeout instead of losing the device when the Vulkan acquire fence wait times out ([@mayocream](https://github.com/mayocream))
- **Reviewed:** 2026-11-20
- **State (2026-11-30):** ready; mergeable; CI no runs (the workflows wait for approval); last update 2026-11-26.
- **Waiting:** 11 days, since 2026-11-19 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Waiting on:** cwfitzgerald (assignee). He must approve the CI workflow runs, decide on agent authorship (both agent-disclosure boxes are checked) and review.
- **Last activity:** 2026-11-26, archsound (not a member), comment: the same device loss on Windows 11 with an NVIDIA RTX 3090 and wgpu-hal 30.0.1 (Bevy). Rendering many frames offscreen with no present queues several seconds of GPU work; the next acquire then waits past 1 s and the device is lost (3 of 3 runs). A local patch that waits again after `VK_TIMEOUT` fixed it. They offer to test this PR on NVIDIA. No maintainer reply.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** no runs. The eight workflows for head `aefea2f44` (CI, CTS, Docs, Shaders and others) have the status `action_required`: GitHub waits for a maintainer to approve runs for this first-time contributor. Only the Mergify checks ran.
- **Summary:** Fixes [#9029](https://github.com/gfx-rs/wgpu/issues/9029). On Windows with `Fifo` or `FifoRelaxed`, the native Vulkan swapchain waits on an acquire fence. A `VK_TIMEOUT` from that wait went through `map_host_device_oom_and_lost_err`, became `DeviceError::Unexpected` and lost the device. With the PR, the swapchain keeps the acquired image index in `pending_acquire` and returns `SurfaceError::Timeout`. The next acquire uses that image and waits on the fence again, and does not acquire a new image. `release_resources` waits on a pending fence before it destroys it. The author tested on an AMD iGPU on Windows 11, also with a reconfigure after each timeout, with the validation layer on. A second user reports the bug on NVIDIA.
- **Findings:**
  1. [low] The PR agrees with the surface error contract, from code. hal `acquire_texture` returns no texture on `Err`, and the held image stays inside the swapchain. The next acquire, `configure` or `unconfigure` handles it. wgpu's `CurrentSurfaceTexture::Timeout` ("skip the current frame and try again later") and `wgpu-types` `SurfaceStatus::Timeout` ("Try reconfiguring your surface") both work with it. WebGPU's `getCurrentTexture` has no timeout, so this does not change WebGPU behavior. On a timeout, `advance_acquire_semaphore` is not called (`wgpu-hal/src/vulkan/swapchain/native.rs:592`), so the next acquire gives the same acquire semaphore, which the held image signals. This is correct.
  2. [low] `native.rs:464-467` `release_resources` waits on the pending fence with `u64::MAX` after `vkDeviceWaitIdle`, before `configure` makes the new swapchain (`instance.rs:1228-1234`). The fence signals when the presentation engine releases the image. After the device is idle, the queued presents finish and release it, so the wait ends in the normal case. A driver that needs one more present to release the image would hang `configure` or `unconfigure`. A bounded wait would remove this risk. The author tested reconfigure on one GPU.
  3. [low] No automated test. A test needs more than 1 s of GPU work in one frame, which is not practical in CI. archsound's offscreen case is a deterministic manual repro. The changelog entry is present.
  4. [low] Agent disclosure: "This PR was automatically created by an Agent" and "The description was automatically written by an Agent" are both checked. "LLM Use?" says Claude Code wrote the change, the repro and the description. "I self-reviewed and fully understand this PR" is checked. The project does not allow fully agentic PRs, so a maintainer must decide.
- **To land:** decide on agent authorship; approve the workflow runs and get green CI; a member approval; optionally a bounded wait in `release_resources`.
- **Release:** effort medium; importance high; It needs a policy decision, a CI run and a review of the swapchain state, and it fixes device loss that users hit on AMD and NVIDIA GPUs on Windows under heavy GPU load.
- **Move-along action:** decide on the agent-authorship policy for this PR, and approve the workflow runs.
- **Depth:** full

#### [#11030](https://github.com/gfx-rs/wgpu/issues/11030): perf(vulkan): keep the framebuffers of render passes that are recorded again ([@tronical](https://github.com/tronical))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (author replied after the last review contact). Last review contact: 2026-11-20, cwfitzgerald, review changes_requested.
- **Verdict:** Land as is
- **Waiting on:** cwfitzgerald (review requested, assignee), to review the LRU change he asked for.
- **Last activity:** 2026-11-21, tronical, pushed `3498543ab` "destroy only the least recently used framebuffers" and offered a larger variant: a per-device cache that drops a framebuffer after 16 unused resets.
- **Approvals:** none. cwfitzgerald requested changes on 2026-11-20 (needs LRU behavior, or the 1.6 ms cost comes back at irregular times). GitHub says `CHANGES_REQUESTED`.
- **CI:** green
- **Summary:** A Vulkan command encoder destroys its cached framebuffers at every `reset_all`, so each render pass makes a new framebuffer each frame. On PowerVR's proprietary driver (TI AM62P) that costs about 1.6 ms of CPU time per pass. The PR keeps the cache across resets. Each entry records a use counter; at a reset, if the cache holds more than `MAX_CACHED_FRAMEBUFFERS` (16), the least recently used entries are destroyed until 16 are left. It updates the module docs and adds a changelog entry under Performance. Connects to [#8031](https://github.com/gfx-rs/wgpu/issues/8031) (unbounded cache) and [#8032](https://github.com/gfx-rs/wgpu/issues/8032) (remove the cache).
- **Findings:**
  1. [low] `wgpu-hal/src/vulkan/command.rs:196-217` The LRU is correct, from code. `framebuffer_uses` increases on each lookup, so `last_used` values are unique; `select_nth_unstable(excess - 1)` gives the `excess`-th oldest value, and `retain` destroys exactly the `excess` entries at or below it. This answers cwfitzgerald's request.
  2. [low] `wgpu-hal/src/vulkan/command.rs:195` A cached framebuffer can outlive its image views. This is valid Vulkan, and a stale entry cannot match again: `FramebufferKey` holds `ResourceIdentity` values, which are unique for the life of the program, so a new view with the same raw handle gives a new key. Stale entries are the oldest, so the LRU removes them first. `reset_all` gets only completed command buffers, so no destroyed framebuffer is in use.
  3. [low] The change helps only passes whose views live across frames. A pass into a view that the app makes each frame, such as the usual view of the surface texture, still makes a new framebuffer each frame. The description says this.
  4. [low] The cap of 16 is from one device. The author did not run the validation layers. The first paragraph of the description is stale: it says the encoder destroys all framebuffers once there are more than 16; the later "Description" section is correct.
  5. [low] PR template: "I self-reviewed and fully understand this PR" is checked. "LLM Use?" says Fable 5.2 helped to measure, develop and test. There are no agent-disclosure boxes.
- **To land:** cwfitzgerald re-reviews and approves.
- **Release:** effort low; importance low; It is about 40 lines of hal code that answer the requested change, and it is a CPU-time gain that matters mostly on PowerVR's proprietary driver.
- **Move-along action:** re-review `3498543ab` and answer the author's offer of a per-device cache.
- **Depth:** full

#### [#11065](https://github.com/gfx-rs/wgpu/issues/11065): vulkan: align VK_EXT_memory_budget checks with gpu-allocator ([@a1x-an](https://github.com/a1x-an))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; Deno enables `MemoryBudgetThresholds` (97/99), so on discrete GPUs without ReBAR a full BAR heap gives false `OutOfMemory` and device loss, and the fix is a real review of about 270 lines of non-test hal logic.
- **Waiting on:** maintainer. No maintainer reply and no reviewer since 2026-11-21.
- **Last activity:** 2026-11-21, a1x-an, opened the PR.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** With `MemoryBudgetThresholds` set, the Vulkan hal checked only the first matching heap before an allocation, and `check_if_oom` lost the device when any heap passed `for_device_loss`, including the small BAR heap (`DEVICE_LOCAL | HOST_VISIBLE`, about 256 MiB). The new `wgpu-hal/src/vulkan/memory_budget.rs` mirrors the memory-type selection of gpu-allocator 0.28. For `CpuToGpu` it masks out over-budget types in `requirements.memory_type_bits`, so gpu-allocator falls back from BAR to host memory. For other locations it checks the one type that gpu-allocator will pick. `check_if_oom` now checks the three allocation locations, not raw heaps, and skips `LAZILY_ALLOCATED` types. It also falls back to the heap size for `heapBudget == 0`, computes the threshold in `u128`, and replaces an `.unwrap()` in `get_memory_properties` with `?`. Fixes [#9745](https://github.com/gfx-rs/wgpu/issues/9745). Supersedes [#10926](https://github.com/gfx-rs/wgpu/issues/10926) (closed 2026-11-18).
- **Findings:**
  1. [medium] `wgpu-hal/src/vulkan/memory_budget.rs:1-2` The module copies the selection order of `gpu_allocator::vulkan::Allocator::allocate` in 0.28 (preferred flags, then required flags, then the `CpuToGpu` retry). I compared it with the 0.28.0 source (`src/vulkan/mod.rs:776-880`) and it matches: `GpuOnly` = first `DEVICE_LOCAL` type; `GpuToCpu` = first `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, else first `HOST_VISIBLE | HOST_COHERENT`; `CpuToGpu` retry = first `HOST_VISIBLE | HOST_COHERENT` in the masked bits. A gpu-allocator upgrade can break this copy without a compile error. The module comment says "re-verify when upgrading"; nothing enforces it. A maintainer must accept this coupling. (From code.)
  2. [low] `wgpu-hal/src/vulkan/memory_budget.rs` `heap_is_within_budget` compares `heapUsage + requirements.size` and ignores gpu-allocator block sizes, so a small request that needs a new 64-256 MiB block can pass the check and still exceed the budget. The description explains why (gpu-allocator does not expose block sizes; see [Traverse-Research/gpu-allocator#295](https://github.com/Traverse-Research/gpu-allocator/issues/295)). This is the same as trunk.
  3. [low] Tests: 11 unit tests in `memory_budget.rs` cover type selection, the arithmetic and `for_device_loss`. No GPU test covers the BAR fallback; CI hardware has no small BAR heap. The author tested on an RTX 2080 Ti (no ReBAR) and an Intel Arc 140V.
  4. [low] Agent disclosure: no agent box is checked. "LLM Use?" says an LLM helped prototype the `memory_budget` logic and unit tests and co-drafted the description; the author says they reviewed all code and tested it. "I self-reviewed and fully understand this PR" is checked.
- **To land:** a hal maintainer accepts the gpu-allocator mirroring and reviews `memory_budget.rs` and the `check_if_oom` change.
- **Move-along action:** assign a Vulkan hal reviewer (inner-daemons or teoxoy); it is the only open fix for [#9745](https://github.com/gfx-rs/wgpu/issues/9745).
- **Depth:** full (unit-test bodies skimmed)

#### [#11122](https://github.com/gfx-rs/wgpu/issues/11122): vulkan: request VK_KHR_portability_enumeration on all platforms ([@mgbilby](https://github.com/mgbilby))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI red (1 failed); last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (no author action after the last review contact). Last review contact: 2026-11-29, inner-daemons, review approved.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; A 7-line change for non-conformant Mesa drivers in bring-up, which needs a fmt fix and one decision about `VK_KHR_portability_subset`.
- **Waiting on:** author (fix `cargo fmt`); then inner-daemons (assignee, approved) to decide finding 1.
- **Last activity:** 2026-11-29, inner-daemons, approved ("LGTM").
- **Approvals:** inner-daemons (collaborator). GitHub still says `REVIEW_REQUIRED` after this approval.
- **CI:** red: "Format & Typos" fails because the new lines in `wgpu-hal/src/vulkan/instance.rs:355-361` have 4 spaces of indent, not 8. The PR caused it.
- **Summary:** Moves `extensions.push(khr::portability_enumeration::NAME)` out of the `cfg!(target_os = "macos")` block, so every platform requests the instance extension when the loader has it, and sets `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_KHR`. The Vulkan loader then also returns portability drivers on Linux and Windows. The author tested Honeykrisp on an M4 under Linux, with `ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER`. Closes [#11121](https://github.com/gfx-rs/wgpu/issues/11121).
- **Findings:**
  1. [medium] `wgpu-hal/src/vulkan/adapter.rs:1599-1601` (trunk) wgpu-hal enables the device extension `VK_KHR_portability_subset` only under `#[cfg(target_vendor = "apple")]`, and records its feature struct only when that extension is enabled (`adapter.rs:713`). A portability driver that the loader now returns on Linux or Windows and that exposes `VK_KHR_portability_subset` gets a device without it. Vulkan requires the application to enable that extension when the device supports it. Also, `TEXTURE_COMPONENT_SWIZZLE` and `MULTISAMPLE_ARRAY` (`adapter.rs:1196-1207`) then fall back to "supported" without the subset's limits, so safe API can use image-view swizzles or multisample arrays that the driver does not support. Fix: enable `VK_KHR_portability_subset` whenever the device supports it, on all platforms. (From code.)
  2. [low] `wgpu-hal/src/vulkan/instance.rs` The flag is set for every user, not only for users that set `ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER`. The hal filter at `adapter.rs:2552` hides only adapters with `conformance_version.major == 0`, so a portability driver with a non-zero conformance version now appears for all users. Consider requesting the extension off Apple only when that flag is set.
  3. [low] The comment at `instance.rs:1046-1047` still says the flag is "which we need on Mac".
  4. [low] No CHANGELOG entry; new adapters can appear on Linux and Windows. The PR does not use the PR template, so it has no agent-disclosure boxes.
- **To land:** author runs `cargo fmt`; enable `VK_KHR_portability_subset` when supported on all platforms (or gate the instance flag on `ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER`); add a CHANGELOG line.
- **Move-along action:** ask inner-daemons if finding 1 changes the approval, and ask the author for the fmt fix.
- **Depth:** full

#### [#11128](https://github.com/gfx-rs/wgpu/issues/11128): Add a safe import of a linear DMA-buf plane as a read-only texture ([@i-am-logger](https://github.com/i-am-logger))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (no author action after the last review contact). Last review contact: 2026-11-29, inner-daemons, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; A new native-only feature of about 1100 changed lines in wgpu-core, wgpu-hal and wgpu, whose safety claim a maintainer disputes.
- **Waiting on:** maintainers, to decide if a safe DMA-buf import is wanted at all; then the author. inner-daemons is the requested reviewer.
- **Last activity:** 2026-11-29, inner-daemons, comment: the import cannot be safe, because wgpu cannot check that the producer released the image to `VK_QUEUE_FAMILY_FOREIGN_EXT` or that nobody writes it while the GPU reads; suggests at most a hook in `create_texture_from_hal` to mark a texture foreign. Not a rejection.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Adds `wgpu::Device::import_dmabuf_texture(fd, &DmabufTextureDescriptor)` (Linux, Vulkan, no `unsafe`), which imports one linear DMA-buf plane as a `TEXTURE_BINDING | COPY_SRC` texture in one of six formats. wgpu-core checks the fd through `/proc/self/fd` and `/proc/self/fdinfo`, the format, the size and the plane bounds. wgpu-hal checks the modifier list, `vkGetPhysicalDeviceImageFormatProperties2` and the image size against `lseek(SEEK_END)`. A new `TextureOwnership::Foreign` makes each command buffer acquire the texture from `VK_QUEUE_FAMILY_FOREIGN_EXT` in its Transit pass and release it in an extra command buffer after it. Also enables `VK_EXT_queue_family_foreign` when supported, changes the hal `texture_from_dmabuf_fd` to return `ImportTextureError`, and adds the hal counter `queue_family_transfers`. 9 GPU tests use udmabuf and skip without `/dev/udmabuf`.
- **Findings:**
  1. [high, design] `wgpu-core/src/device/dmabuf.rs:131-136` The safe API takes an fd whose memory another process or device can write at any time. The PR says a concurrent write gives a "torn image, never undefined behaviour", because no Rust reference points into the memory. But the foreign acquire is only defined if the producer released the image; wgpu cannot check this, and a concurrent producer write while the GPU reads is a data race on the memory that wgpu cannot prevent. wgpu's mapping API exists to prevent this class of hazard. This agrees with inner-daemons' comment. If a maintainer agrees that this is not safe, the API must become `unsafe` or change to the hook that inner-daemons suggests. (From code.)
  2. [medium] `wgpu-hal/src/vulkan/device.rs` `texture_from_dmabuf_fd` changes the contract of an existing unsafe hal API. It now fails without `VK_EXT_queue_family_foreign` and with an instance older than Vulkan 1.1, accepts only modifiers with `drm_format_modifier_plane_count == 1`, and its safety section now requires the caller to acquire from `QueueFamily::Foreign` before each use. Existing hal callers get new errors and a new obligation. The CHANGELOG mentions only the new error type. (From code.)
  3. [medium] Conflict with [#10629](https://github.com/gfx-rs/wgpu/issues/10629) (multi-planar DMA-buf import): both rewrite `texture_from_dmabuf_fd` and add a `wgpu_hal::vulkan::ImportTextureError` with different variants and different signatures ([#10629](https://github.com/gfx-rs/wgpu/issues/10629): `plane_layouts: &[DmaBufPlaneLayout], alias: bool`; this PR: `stride, offset`). The `plane_count == 1` check in this PR's `dmabuf_import_extent` would reject [#10629](https://github.com/gfx-rs/wgpu/issues/10629)'s multi-plane modifiers if both land as written. The description says "either can rebase on the other"; that is a real rework, not a text merge. (From code.)
  4. [low] `wgpu-core/src/command/mod.rs:1088` and `wgpu-core/src/device/queue.rs:1823` For every command buffer of every user, `foreign::acquire` and `foreign::used` walk all used textures to look for foreign ones. This is a cost on the hot submit path for a feature that few users use. A device-level "has foreign textures" flag would remove it.
  5. [low] The texture is created in `UNDEFINED` layout, and the tracker starts at `FOREIGN_RESTING` (`GENERAL`), so the first acquire barrier has `oldLayout = GENERAL`. The description cites VUID-VkImageMemoryBarrier-srcQueueFamilyIndex-12332 for this and says the sync validation layer reports nothing. I did not check that VUID.
  6. [low] The description says 10 tests; `dmabuf_import.rs` lists 9. CI has no `/dev/udmabuf`, so CI runs only the refusal paths.
  7. [low] Agent disclosure: "This PR was automatically created by an Agent" and "The description was automatically written by an Agent" are checked. "I self-reviewed and fully understand this PR" is not checked ("[the owner ticks this]"). As submitted, this is a fully agentic PR, which the repository does not allow.
- **To land:** maintainers decide on safe vs unsafe vs a hook in `create_texture_from_hal`; the author ticks the self-review box; then rework to the decided shape, coordinated with [#10629](https://github.com/gfx-rs/wgpu/issues/10629).
- **Move-along action:** cwfitzgerald confirms inner-daemons' position on the safety claim, so the author does not rework in the wrong direction.
- **Depth:** full (GPU test bodies skimmed)

#### [#11133](https://github.com/gfx-rs/wgpu/issues/11133): [hal vulkan] Work around Mali r20 zero-sized dispatch, depth-stencil layout and workgroup limit bugs ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; Three small, separate driver workarounds that fix device loss and hangs on Mali-G52 and Adreno 540 phones, with one workaround-bit clash to fix.
- **Waiting on:** maintainer. No maintainer reply and no reviewer since 2026-11-27.
- **Last activity:** 2026-11-28, matthargett, last update of the PR body.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Three independent commits, found with the WebGPU CTS on a Mali-G52 (Arm driver `r20p0`, Android 10). (1) `dispatch_workgroups` in the Vulkan hal returns early when a dimension is 0, for all drivers; Mali stalled or lost the device and the Adreno 540 hung on such dispatches. (2) New workaround `AVOID_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_LAYOUT` (Arm proprietary, driver `v1.r<N>p` with N <= 20) uses `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` in place of `DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL`, in barriers, attachment keys and pipeline render-pass keys. (3) `max_compute_workgroups_per_dimension` is clamped to the product of the workgroup size limits and to `u32::MAX - 1`; Mali reports `u32::MAX`. Part of a set with [#11131](https://github.com/gfx-rs/wgpu/issues/11131), [#11132](https://github.com/gfx-rs/wgpu/issues/11132), [#11134](https://github.com/gfx-rs/wgpu/issues/11134) and [#11135](https://github.com/gfx-rs/wgpu/issues/11135).
- **Findings:**
  1. [medium] `wgpu-hal/src/vulkan/mod.rs:632` The PR adds `AVOID_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_LAYOUT = 1 << 5`. [#10991](https://github.com/gfx-rs/wgpu/issues/10991) (same author, at its head of 2026-11-27) adds `BUFFER_SIZES_IN_PUSH_CONSTANTS = 1 << 5` and `FORCE_NUM_WORKGROUPS = 1 << 6` after trunk's `DISABLE_TIMELINE_SEMAPHORES = 1 << 4`. If both land as written, two flags share bit 5 and each turns on the other. The PR that lands second must renumber. Git will not show a conflict if the two definitions sit at different lines. (From code.)
  2. [low] `wgpu-hal/src/vulkan/conv.rs:279-287` All layout paths that can give `DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL` go through `Workarounds::image_layout`: `barrier_image_layout`, `make_attachment_key` and the pipeline's compatible render-pass key (`device.rs:2274`). The copy paths at `command.rs:465,525` use `COPY_SRC` and cannot give that layout. When the pass also samples the depth aspect, the image is sampled in an attachment layout, which Vulkan does not allow; the flag's doc says this and the gate limits it to Arm `r20` and older. Only `r20` was tested.
  3. [low] `wgpu-hal/src/vulkan/adapter.rs:1939-1955` The comment says WebGPU expects the limit to be no larger than the product of the three size limits. I did not find this rule in wgpu-types or wgpu-core. The `u32::MAX - 1` clamp alone gives the CTS a value to reject. On conformant desktop drivers the product is at least 1M, so the clamp does not go below the WebGPU default of 65535. Ask the author for the source of the rule or remove that part.
  4. [low] Only direct dispatches are skipped; a zero indirect dispatch still reaches the driver. The description says [#10991](https://github.com/gfx-rs/wgpu/issues/10991) handles the related Adreno indirect bug.
  5. [low] Tests: one unit test for the driver-version parser. No GPU test for the zero dispatch; CI has no Mali or Adreno. `CHANGELOG.md` will conflict as text with [#11065](https://github.com/gfx-rs/wgpu/issues/11065) and [#11135](https://github.com/gfx-rs/wgpu/issues/11135) (same Vulkan list).
  6. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked; "The description was automatically written by an Agent" is not checked, but "LLM Use?" says Claude Code found the problems, wrote the code and ran the tests. "I self-reviewed and fully understand this PR" is checked. "The PR is minimal" is not checked. A maintainer must decide if this is within the policy on agentic PRs.
- **To land:** a hal reviewer accepts the three workarounds; agree with [#10991](https://github.com/gfx-rs/wgpu/issues/10991) on bit numbers; fix or source the limit comment; maintainer decision on agent authorship.
- **Move-along action:** tell the author to renumber against [#10991](https://github.com/gfx-rs/wgpu/issues/10991), then request a Vulkan hal review.
- **Depth:** full

#### [#11135](https://github.com/gfx-rs/wgpu/issues/11135): [hal vulkan] Fail the pipeline, not the device, when the driver rejects it ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI red (2 failed); last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (author pushed after the last review contact). Last review contact: 2026-11-29, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; A driver that rejects a valid pipeline loses the whole device on Vulkan, and the fix changes error behavior in Vulkan, DX12 and deno_webgpu with a CI fix to do.
- **Waiting on:** author (fix Windows clippy); inner-daemons (review requested 2026-11-29).
- **Last activity:** 2026-11-29, matthargett, replies to bherbruck (logging split out to [#11172](https://github.com/gfx-rs/wgpu/issues/11172)) and to inner-daemons (other backends already fail only the pipeline; a DX12 commit was added).
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** red: "Clippy Windows x86_64" and "Clippy Windows aarch64" fail with `method into_pipeline_result is never used` at `wgpu-hal/src/auxil/dxgi/result.rs:8`. The dxgi helpers build without the DX12 back end (Vulkan on Windows), where nothing calls the new method. The PR caused it.
- **Summary:** Four commits. (1) Vulkan `map_pipeline_err` maps out-of-memory and `VK_ERROR_DEVICE_LOST` to device errors and all other results of `vkCreate{Graphics,Compute,RayTracing}Pipelines` to `PipelineError::Linkage` with the command and result, so wgpu-core reports an internal pipeline error and keeps the device. Temporary shader modules are now destroyed before the result is checked, which also stops a leak on failure. (2) `map_host_device_oom_err`, `map_host_oom_err` and `map_device_oom_err` map `VK_ERROR_DEVICE_LOST` to `DeviceError::Lost`, not `Unexpected`. (3) DX12 pipeline creation loses the device on `DXGI_ERROR_DEVICE_REMOVED`/`RESET`; other failures stay `Linkage` and name the D3D12 call. (4) deno_webgpu keeps the message of internal errors and rejects `create*PipelineAsync` with reason `"internal"` for internal errors. Updates eight MoltenVK test expectations. Mentions [#10027](https://github.com/gfx-rs/wgpu/issues/10027).
- **Findings:**
  1. [medium] `wgpu-hal/src/auxil/dxgi/result.rs:5-12` CI red (see **CI**). Gate the method with `#[cfg(dx12)]` or move it to the DX12 back end. (From CI log.)
  2. [low] `wgpu-hal/src/auxil/dxgi/result.rs:20-33` DX12 maps `E_OUTOFMEMORY` during pipeline creation to `Linkage` (an internal error), while Vulkan maps out-of-memory to `DeviceError::OutOfMemory`. DX12 behaved this way before the PR too, so it is not a regression, but the new doc on `PipelineError::Linkage` does not cover it.
  3. [low] `wgpu-hal/src/vulkan/mod.rs:1841-1846` `map_host_device_oom_and_lost_err` is now the same as `map_host_device_oom_err`.
  4. [low] Scope: Vulkan pipeline errors, Vulkan device-lost mapping, DX12 and deno_webgpu in one PR; "The PR is minimal" is checked. Each commit is independent, and the author asks for a rebase merge.
  5. [low] Conflict with [#11134](https://github.com/gfx-rs/wgpu/issues/11134) (same author): both add a new `#### deno_webgpu` section at the same place in `CHANGELOG.md`. The code does not overlap ([#11134](https://github.com/gfx-rs/wgpu/issues/11134) changes `destroy` at `deno_webgpu/device.rs:148`; this PR changes lines 568 and 608 and `error.rs`). `CHANGELOG.md` will also conflict as text with [#11065](https://github.com/gfx-rs/wgpu/issues/11065) and [#11133](https://github.com/gfx-rs/wgpu/issues/11133).
  6. [low] Tests: unit tests for the result mapping. No GPU test triggers a driver rejection; the MoltenVK expectations changed from `unexpected_error` to `panic("vk... failed: ERROR_INITIALIZATION_FAILED")`.
  7. [low] Agent disclosure: "This PR was automatically created by an Agent" is checked; "The description was automatically written by an Agent" is not checked. "LLM Use?" says Claude Code wrote the code and the probe and ran the tests. "I self-reviewed and fully understand this PR" is checked. A maintainer must decide if this is within the policy on agentic PRs.
- **To land:** fix Windows clippy; inner-daemons reviews; resolve the CHANGELOG conflict with whichever of [#11134](https://github.com/gfx-rs/wgpu/issues/11134), [#11133](https://github.com/gfx-rs/wgpu/issues/11133) and [#11065](https://github.com/gfx-rs/wgpu/issues/11065) lands first; maintainer decision on agent authorship.
- **Move-along action:** ask the author to fix the dead-code error, then ping inner-daemons, who agreed that pipeline rejection should fail only the pipeline.
- **Depth:** full

## GLES, DX12, present and platform

#### [#10515](https://github.com/gfx-rs/wgpu/issues/10515): Fix support for Emscripten (v6.0.10+) by making it use `web-sys` ([@almarklein](https://github.com/almarklein))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; mergeable; CI red (4 failed); last update 2026-10-27.
- **Waiting:** 34 days, since 2026-10-27 (no author action after the last review contact). Last review contact: 2026-10-27, ErichDonGubler, review changes_requested.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; CI is red from the PR and the author is inactive.
- **Waiting on:** author. grovesNL (2026-10-07) proposed option 1: make Emscripten identical to `wasm32-unknown-unknown` for both WebGL and WebGPU, which needs a small glow change. The author agreed on 2026-10-09 to "have a stab" and has not pushed since 2026-10-07.
- **Last activity:** 2026-10-27, ErichDonGubler, changed their approval to CHANGES_REQUESTED because CI is red. 10 days. (andyleiserson dequeued the PR from Mergify on 2026-10-16.)
- **Approvals:** ErichDonGubler approved on 2026-10-05 and replaced the approval with CHANGES_REQUESTED on 2026-10-27.
- **CI:** red: Clippy Emscripten, Test Linux x86_64, Test Windows x86_64, Test Mac aarch64. Related. Erich saw `UnwindSafe` errors after wasm-bindgen became a dependency, and the current diff removes the Emscripten wgpu-core and wgpu-hal deps.
- **Summary:** Makes `web` and `webgpu` cfgs true on Emscripten, and drops the Emscripten-specific dep block in `wgpu/Cargo.toml`.
- **Findings:**
  1. [high] `wgpu/Cargo.toml` The PR removes the `target_os = "emscripten"` block that pulls in `wgpu-core` and `wgpu-hal`. But `webgl` in `wgpu/build.rs` still excludes Emscripten, so the GLES-on-Emscripten path is left in an inconsistent state. CI confirms the breakage.
  2. [medium] The agreed direction (option 1) is a different and larger change: route Emscripten through the web glow backend and remove the `cfg(Emscripten)` branches across wgpu and the examples. The current diff does not do this.
  3. [low] `wgpu/Cargo.toml` `cfg(all(target_family = "wasm" ))` has a stray `all(` and space. It should be `cfg(target_family = "wasm")`.
  4. [low] There is no CI coverage that builds for Emscripten 6.0.10+ with wasm-bindgen. Only a link to an external PoC repo exists.
- **To land:** implement option 1 (with any needed glow change), make all CI green, and get a re-review.
- **Move-along action:** ping author. Ask whether they plan option 1. If not, close it in favour of a maintainer or community PR (DouglasDwyer has a prototype branch; grovesNL prototyped option 1).
- **Depth:** full

#### [#10775](https://github.com/gfx-rs/wgpu/issues/10775): feat(hal/dx12): Extension to restrict enumeration to a specific adapter LUID ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, teoxoy, comment.
- **Verdict:** Needs a bit of work (a design decision is open; the code is in good shape)
- **Release:** effort high; importance normal; It sets the pattern for all future backend extensions and the reviewers do not agree on the safety mechanism yet, and it is a feature for a small audience (DX12 multi-GPU, mainly Firefox).
- **Waiting on:** andyleiserson and teoxoy, to agree on the safety mechanism (finding 1). teoxoy replied on 2026-11-30 and asked for andyleiserson's view. A maintainer decision can end the discussion. Then a rebase.
- **Last activity:** 2026-11-30, teoxoy, replied to andyleiserson's comment of 2026-11-25. teoxoy reviewed on 2026-11-23 (COMMENTED). The last push was a rebase on 2026-11-20.
- **Approvals:** none (review decision `REVIEW_REQUIRED`)
- **CI:** green
- **Summary:** Lands part of the [#10304](https://github.com/gfx-rs/wgpu/issues/10304) extension API. It adds `wgt::BackendMap`, `BackendAdapterOptionsMap`, an `Extensions<T>` token that is unsafe to construct, `hal::Api::AdapterOptions`, an `options` argument on `hal::Instance::enumerate_adapters`, `dx12::Dx12AdapterOptions { luid }`, and a public `wgpu::Instance::request_adapters(options, extensions)`. A DX12 GPU test covers select-by-LUID and `NotFound` for an unknown LUID. Fixes [#9932](https://github.com/gfx-rs/wgpu/issues/9932).
- **Findings:**
  1. [medium] Design decision. teoxoy (2026-11-23) proposes to remove `Extensions<T>` and make `BackendAdapterOptionsMap::set` `unsafe`, or else rename the token to `BackendExtensions`. andyleiserson (2026-11-25) lists risks of an unsafe `set`: a later mutating method that is not marked unsafe; whether `remove` must be unsafe; parameterizations that are fully safe. He accepts either choice. teoxoy (2026-11-30) answers that `set` and `remove` are the only methods, that `remove` is safe, and that the map is only for hal options, which are unsafe by nature. He does not object to landing as is. This sets the pattern for [#10304](https://github.com/gfx-rs/wgpu/issues/10304) and [#4067](https://github.com/gfx-rs/wgpu/issues/4067), so decide it before merge.
  2. [low-medium] `wgpu/src/backend/wgpu_core.rs:882` `request_adapter` passes `options.apply_limit_buckets`, where trunk passes `false` (trunk `wgpu_core.rs:850`). This fixes a separate bug: trunk ignores the user's `apply_limit_buckets`. It changes the adapter limits for users who set it, has no changelog entry, and is not related to the LUID filter. Make it a separate commit with its own changelog entry.
  3. [low] The changelog entry covers only the LUID filter. It does not mention `wgpu::Instance::request_adapters`, `wgpu::Extensions`, `BackendAdapterOptionsMap`, or the breaking `hal::Instance::enumerate_adapters` signature.
  4. [low] `wgpu-types/src/backend.rs:298, 306` `BackendMap::get` and `remove` call `downcast_ref::<T>().unwrap()` and `downcast::<T>().unwrap()`. `__backend_map_private` is `pub` (`backend.rs:235`), so a downstream crate can implement the sealed traits for its own type with the DX12 key and make `request_adapters` panic. This needs deliberate misuse and `unsafe { Extensions::new(..) }`. It is a panic, not UB.
  5. [low] `wgpu-hal/src/lib.rs:693` The doc on `Api::AdapterOptions` names `request_adapter_ext`, which does not exist.
  6. [low] `wgpu-core/src/instance.rs:454, 609` `request_adapter` and `request_adapters` both use `profiling::scope!` and `api_log!` with the name "Instance::request_adapter". `request_adapter` calls `request_adapters`, so each call logs twice with one name.
  7. [low] `wgpu-types/src/backend.rs:387, 477` `backend_type!` is `#[macro_export]` (public API), but nothing uses it. Its doc example names `wgt::BackendDeviceOptions`, which does not exist. The `BackendMap` doc (`backend.rs:275`) says that `SomeTrait` "is implemented by the value type for each backend", which is not true for `BackendAdapterOptions`.
- **To land:** a decision on the token or an unsafe `set`; a split of the `apply_limit_buckets` change; changelog entries for the new public API; a fix for the stale doc references; a rebase; a member approval.
- **Move-along action:** Tell andyleiserson and teoxoy which safety mechanism to use (dedicated token or unsafe `set`), so that the thread can close.
- **Depth:** targeted (the commits of 2026-11-20 have author dates from September to November 2026, so the push is a rebase. Checked every old finding at the new head. Read the new review thread in full. Did not read the full diff again.)

#### [#10778](https://github.com/gfx-rs/wgpu/issues/10778): Make `wayland-sys`'s `dlopen` feature togglable ([@HigherOrderLogic](https://github.com/HigherOrderLogic))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; mergeable; CI red (15 failed); last update 2026-10-29.
- **Waiting:** 32 days, since 2026-10-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; It breaks the macOS, iOS and Android builds as written.
- **Waiting on:** maintainer: decide if the feature is wanted. No maintainer has replied. Then the author fixes CI.
- **Last activity:** 2026-10-29, HigherOrderLogic, opened the PR. 8 days.
- **Approvals:** none
- **CI:** red: Clippy Linux x86_64/aarch64, Clippy MacOS x86_64/aarch64, Clippy IOS, Clippy Android aarch64, Clippy OpenHarmony, Clippy cts_runner, Core MSRV Linux/MacOS, Test Linux x86_64, Test Mac aarch64, API Validation/Operation Linux, Other Linux. Related. When the feature is off, `wayland-sys` (a `cfg(unix)` dep) links to libwayland at compile time on every unix target.
- **Summary:** Moves `wayland-sys/dlopen` behind a new `wgpu-hal/wayland-dlopen` feature, which is on in `wgpu`'s default features only, and adds direct-link imports in `gles/egl.rs`.
- **Findings:**
  1. [high] `wgpu-hal/Cargo.toml` `wgpu-hal` without the new feature (wgpu-core and wgpu-hal users such as Firefox and Servo, and `wgpu` users with `default-features = false`, for example Bevy) now links libwayland-client and libwayland-egl at build time. That breaks builds on macOS, iOS and Android, and adds a hard runtime dep on X11-only Linux. Dynamic loading must stay the default for every crate, not only for `wgpu`'s defaults.
  2. [medium] Cargo features are additive, so "link at compile time" can only win when nobody in the graph enables `wayland-dlopen`. The design needs a maintainer decision. Options: an opt-in `wayland-link` feature with dlopen as the fallback in code, or no change (use `wayland-sys`'s own features from the app).
  3. [low] Missing CHANGELOG entry for a new `wgpu` feature.
  4. [low] `wgpu-hal/src/gles/egl.rs` The `#[cfg(all(unix, not(feature = "wayland-dlopen")))]` imports are not limited to Linux/BSD, which adds to the non-Linux breakage.
- **To land:** a maintainer decision that the feature is wanted. Keep dlopen the default for wgpu-hal and wgpu-core. Fix CI on all targets. Add a CHANGELOG entry.
- **Move-along action:** decide whether wgpu should offer compile-time libwayland linking at all. If yes, ping the author with the "dlopen stays default at the hal level" constraint. If no, close it with that reason.
- **Depth:** full

#### [#10866](https://github.com/gfx-rs/wgpu/issues/10866): Detach GLES renderbuffers when reusing draw framebuffers ([@shtse8](https://github.com/shtse8))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, teoxoy, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; One small test fix, a changelog entry and a rebase are left, and the fix is an Android Emulator GLES workaround.
- **Waiting on:** author (shtse8): fix the compile error of the test in the merge queue run (see CI), then a new queue request. teoxoy (assigned) asked on 2026-11-30 "could you address the issue?".
- **Last activity:** 2026-11-30, teoxoy (MEMBER), comment asking the author to address the issue. 2026-11-23, teoxoy approved and queued the PR (`@Mergifyio queue`); Mergify removed it from the queue with reason `CHECKS_FAILED`.
- **Approvals:** teoxoy (MEMBER), 2026-11-23. Review decision APPROVED.
- **CI:** the checks on the PR head are green, because the PR head has not been tested with current trunk. The Mergify queue run (draft PR [#11100](https://github.com/gfx-rs/wgpu/issues/11100), stacked on [#10980](https://github.com/gfx-rs/wgpu/issues/10980)) failed 6 jobs: Clippy Android aarch64, Clippy OpenHarmony aarch64, Clippy WebAssembly, MSRV Minimal Versions, Test Linux x86_64, Test Windows x86_64. I read the log of Clippy Android aarch64: error E0063, missing field `texture_binding_view_dimension` in the `TextureDescriptor` at `tests/tests/wgpu-gpu/framebuffer_reuse.rs:30`. I checked that the test file at the PR head has no such field. The PR caused it (the PR's own test is out of date with trunk). I did not read the logs of the other 5 jobs. They compile the same test crate, so the same error is the likely cause.
- **Summary:** When the GLES queue reuses its draw framebuffer, it now also calls `glFramebufferRenderbuffer(..., 0)` for the depth-stencil slot and every color slot, not only `glFramebufferTexture2D(..., 0)`. The Android Emulator guest GL client tracks texture and renderbuffer attachments separately, so a stale multisampled renderbuffer gives `GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE`. Adds a GPU regression test that goes from a 4x MSAA pass to single-sampled passes.
- **Findings:**
  1. [medium] `tests/tests/wgpu-gpu/framebuffer_reuse.rs:30` The `TextureDescriptor` literal has no `texture_binding_view_dimension` field, so the test crate does not compile against current trunk (merge queue run, see CI). Add `texture_binding_view_dimension: None` and rebase.
  2. [low] `wgpu-hal/src/gles/queue.rs:1143-1172` The workaround runs on every render pass on every GL driver: one extra call for depth-stencil and one for each of `max_color_attachments` (typically 8). It is spec-legal and cheap, but it is an emulator workaround that is not gated. Consider detaching only the slots that the previous pass attached, or accept the cost knowingly.
  3. [low] `tests/tests/wgpu-gpu/framebuffer_reuse.rs` The test does not reproduce the bug on CI drivers (Mesa llvmpipe, Metal and others accept texture-only detach), so it passes with and without the fix. It is still a useful smoke test. The author says this in the description.
  4. [low] No CHANGELOG entry for a user-visible GLES fix (Android Emulator).
  5. [low] `tests/tests/wgpu-gpu/framebuffer_reuse.rs:16-28` The `ShaderModuleDescriptor` literal is not indented by rustfmt (rustfmt skips it because of the long string literal). Cosmetic.
  6. [low] The description omits the template's "LLM Use?" section and the checklist, so there is no agent disclosure.
  7. [info] The Mac job failure of 2026-11-06 (`wait_on_submission_with_timeout`, a timing flake on Metal) does not show on the current head.
- **To land:** fix the test field and rebase; add a CHANGELOG entry; ask for the "LLM Use?" section; then queue again (teoxoy approved already).
- **Move-along action:** none for you. teoxoy has the PR. Wait for the author, then re-queue.
- **Depth:** full (2026-11-13). The test field was checked on 2026-11-30.

#### [#10981](https://github.com/gfx-rs/wgpu/issues/10981): Prefer an 8-bit-per-channel EGL config when choosing the GLES framebuffer configuration ([@Victorbs-01](https://github.com/Victorbs-01))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-18.
- **Waiting:** 12 days, since 2026-11-18 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It has no review, and it can change the EGL config order on all EGL platforms.
- **Waiting on:** maintainer (first review; policy decision on an agent-written PR).
- **Last activity:** 2026-11-18, Victorbs-01, opened the PR.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** In `choose_config`, each EGL tier first asks for a config with `RED_SIZE`/`GREEN_SIZE`/`BLUE_SIZE` 8. If that gives no config, it uses the original attribute list. The cause: SwiftShader on the Android 11 emulator lists an RGB565 config first when no alpha is requested, so presented colors were quantized. Changelog entry added.
- **Findings:**
  1. [medium] `wgpu-hal/src/gles/egl.rs:155-171` from code and the EGL sort rules: EGL treats a color size as a minimum and, for each color size in the request, sorts configs with more color bits first. Before this PR no color size was requested, so that rule did not apply. Now a driver that lists 10-bit configs (for example RGB10_A2 on Mesa) can return one first. The change applies to every EGL platform (Linux, Android, ANGLE), not only SwiftShader. The only test is one emulator. Ask the author to check this, or to pick the first config with exactly 8 bits from a full `choose_config` list.
  2. [low] `wgpu-hal/src/gles/egl.rs:167-170` The `_ =>` arm also catches an `Err` from the 8-bit request and retries without a log. The original request then logs its own error, so the effect is small.
  3. [low] No automated test. The description says "Lavapipe control run on the same emulator image: no behavior change", but Lavapipe is a Vulkan driver and does not use this EGL code.
  4. [low] Agent disclosure: both "automatically created by an Agent" and "description was automatically written by an Agent" are checked. "LLM Use?" says an agent wrote the code and the description, and the human reviewed and approves it. The self-review box is checked. First-time contributor. A maintainer must decide if this is within the policy on agentic PRs.
- **To land:** a policy decision on agent authorship; an answer on the 10-bit config ordering. Can land before the release only if both are settled this week.
- **Move-along action:** ask the author about configs with more than 8 bits per channel on desktop Mesa.
- **Depth:** full (two-file diff)

#### [#11038](https://github.com/gfx-rs/wgpu/issues/11038): Keep surface contents between presents and report buffer age (DX12 dirty rects) ([@AhmiDarrow](https://github.com/AhmiDarrow))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance low; It adds new public surface API that needs a design decision, a rebase, a Vulkan fix and tests, and it is a new feature with a limited audience.
- **Waiting on:** cwfitzgerald (assignee). He must decide on the API. Then the author must rebase and fix the findings.
- **Last activity:** 2026-11-20, AhmiDarrow, opened the PR with one commit. The PR has no comments and no reviews.
- **Approvals:** none. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** green on the 2026-11-20 head. The PR has conflicts with trunk, so CI must run again after the rebase.
- **Summary:** The PR adds `SurfaceConfiguration::preserve_contents` (opt-in) and `SurfaceTexture::buffer_age()` with the EGL buffer-age convention (`0` = contents unknown, `n` = frame from `n` presents ago). On DX12 the flag selects `DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL`, and `present_with_damage` sends its rects to `Present1` as dirty rects. A change of the flag makes a new swap chain. On Vulkan, wgpu-core puts a kept image in the `PRESENT` state and marks it initialized, so it is not cleared or transitioned from `UNDEFINED`. Metal, GLES and WebGPU report age `0`. It builds on [#10152](https://github.com/gfx-rs/wgpu/issues/10152) and is part of [#2869](https://github.com/gfx-rs/wgpu/issues/2869).
- **Relation to cwfitzgerald's work:** The conversation has no comment from cwfitzgerald and no request for this work. The body names only [#10152](https://github.com/gfx-rs/wgpu/issues/10152) and [#2869](https://github.com/gfx-rs/wgpu/issues/2869). Nothing in the conversation links the PR to his branch `damage-present-regions`. The topic overlaps (damage regions at present time), so he must compare the PR with that branch.
- **Findings:**
  1. [medium] `wgpu-hal/src/vulkan/swapchain/native.rs:241` The Vulkan swap chain is made with `.clipped(true)`. The Vulkan spec says that with `clipped = VK_TRUE`, pixels of a presentable image that are hidden by another window have undefined contents when read back. A kept image can then report `age > 0` with wrong pixels in regions that were hidden. With `preserve_contents`, the swap chain must use `clipped(false)`. From code.
  2. [medium] `wgpu-core/src/present.rs:200` The Vulkan path depends on the contents of a presentable image surviving present and re-acquire. The PR gives no spec reference for this, and it was tested on one NVIDIA driver only. Vulkan has no buffer-age query like EGL. A maintainer must decide if this is acceptable or if Vulkan must report `0`. From code.
  3. [medium] `wgpu-types/src/surface.rs` `preserve_contents` is a new public field of `wgt::SurfaceConfiguration`. All code that builds the struct literal breaks (the PR changes six examples and `deno_webgpu` for this reason). The CHANGELOG entry is under "General", not under breaking changes. From code.
  4. [low] The PR adds no test in the repository. The "Tests demonstrate" box is checked, but the only test is a downstream port to v30.0.2. A GPU test can check that `buffer_age()` is `0` without the flag and on the first frames.
  5. [low] `wgpu-hal/src/dx12/mod.rs:1421` A change of `preserve_contents` releases the old swap chain and makes a new one for the same window. This path was not tested on hardware per the description (only the 40-frame downstream test).
  6. [low] The PR body has no agent-disclosure section. The self-review box is checked.
- **To land:** Decide on the API. Rebase. Use `clipped(false)` on Vulkan when the flag is set, or report age `0` on Vulkan. Move the CHANGELOG entry to breaking changes. Add a GPU test.
- **Move-along action:** Compare with the `damage-present-regions` branch and post the API decision on the PR.
- **Depth:** full

#### [#11062](https://github.com/gfx-rs/wgpu/issues/11062): fix(gles): present and use compute shaders with NVIDIA on X11 ([@paulmenzel](https://github.com/paulmenzel))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer (first review, and a choice between this PR and [#11167](https://github.com/gfx-rs/wgpu/issues/11167) for the GL version change). No maintainer has replied.
- **Last activity:** 2026-11-29, tobdub, comment: on an NVIDIA Jetson with Wayland, the context is 4.6 with this PR, but `eglCreateWindowSurface` fails with `EGL_BAD_ATTRIBUTE` because of `EGL_SINGLE_BUFFER`. [#11181](https://github.com/gfx-rs/wgpu/issues/11181) is the fix for that.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Two independent commits in `wgpu-hal/src/gles/egl.rs`. (1) `choose_config` also returns whether the config has `EGL_WINDOW_BIT`, and an X11 or Wayland surface is presentable with a window-capable config even if no config is `EGL_NATIVE_RENDERABLE`. NVIDIA's X11 EGL has no native-renderable config, so trunk refuses presentation there. (2) On EGL, ask for desktop GL 4.6, then 4.5 and lower to 3.3, and take the first context the driver grants. NVIDIA grants exactly 3.3 on trunk, which has no compute shaders, so device creation fails in indirect validation. Tested by the author on NVIDIA X11 and llvmpipe; testers confirm NVIDIA on Wayland (Jay) and Mali on Wayland. Changelog entries added. Part of [#4751](https://github.com/gfx-rs/wgpu/issues/4751).
- **Findings:**
  1. [medium] `wgpu-hal/src/gles/egl.rs:1082` from code: the new `presentable` rule accepts the "presentation" tier (window bit, not native-renderable) on X11 and Wayland. The code comment at `egl.rs:167` says that this tier "has been confirmed to malfunction on Intel+NV laptops". The PR removes the guard for exactly that case, and no hybrid laptop was tested. ANGLE (`AngleX11`) and the default-display path (`WindowKind::Unknown`) stay excluded. Ask for one test on a PRIME laptop, or accept the risk (Vulkan is the default back end there).
  2. [medium] Overlap: the second commit is the same change as [#11167](https://github.com/gfx-rs/wgpu/issues/11167) (same version list, same place). The two PRs conflict in `egl.rs`. This PR logs each failed version and has a changelog entry; [#11167](https://github.com/gfx-rs/wgpu/issues/11167) has neither. The author of [#11167](https://github.com/gfx-rs/wgpu/issues/11167) offers to close it.
  3. [low] On NVIDIA with Wayland, this PR alone does not present: the surface needs `EGL_BACK_BUFFER` ([#11181](https://github.com/gfx-rs/wgpu/issues/11181)). Land the two together.
  4. [low] `wgpu-hal/src/gles/egl.rs:640` from code: each version tries the robustness chain (core, EXT, none) before the next version. A driver that grants 4.6 only without robust access now gets 4.6 without robust access, where trunk could get 3.3 with it. The GLES back end does not rely on robust access for bounds checks (`adapter.rs:1016`), so the effect is small. A driver without 4.x makes up to 21 failed `eglCreateContext` calls at startup.
  5. [low] No automated test; hardware-only reports. The description has no checklist and no agent-disclosure lines. "LLM Use?" says "Assisted by claude-opus-5.5."
- **To land:** pick this PR or [#11167](https://github.com/gfx-rs/wgpu/issues/11167) for the version change; decide on finding 1; fill in the template checklist with the disclosure; land with [#11181](https://github.com/gfx-rs/wgpu/issues/11181).
- **Move-along action:** decide to take the version change from this PR and close [#11167](https://github.com/gfx-rs/wgpu/issues/11167), then ask for a PRIME-laptop test or accept the risk.
- **Release:** effort medium; importance normal; Two hardware-dependent EGL changes that need a maintainer decision, and they fix the GL back end on NVIDIA and Mali Linux, where Vulkan is the usual back end.
- **Depth:** full

#### [#11063](https://github.com/gfx-rs/wgpu/issues/11063): feat(dx12, hlsl-out): Support `clip-distances` on DX12 ([@JMS55](https://github.com/JMS55))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort medium; importance normal; About 130 lines of new HLSL back-end code and a limit-bucket change need a real review, and the feature has a limited audience.
- **Waiting on:** maintainer. Review requested from ErichDonGubler on 2026-11-21. No review yet.
- **Last activity:** 2026-11-27, JMS55, merged trunk into the branch.
- **Approvals:** none.
- **CI:** green, including the new `CLIP_DISTANCES_SPLIT` GPU test on the Windows (DX12) jobs.
- **Summary:** Fixes [#10393](https://github.com/gfx-rs/wgpu/issues/10393). Adds `Features::CLIP_DISTANCES` on DX12 and `Caps::CLIP_DISTANCES` to the HLSL back end. A WGSL `array<f32, N>` with the `clip_distances` built-in becomes one `floatN` in `SV_ClipDistance0` for N up to 4, or a `float4` plus a `float(N-4)` in `SV_ClipDistance1` for N from 5 to 8. The entry point return path and the mesh shader output copy pack the array into these vectors. Adds HLSL snapshots (vertex and mesh), a split case in `clip-distances.wgsl`, and a GPU test with 6 clip distances.
- **Findings:**
  1. [low] `wgpu-core/src/limits.rs:350` Moves `CLIP_DISTANCES` into `UPLEVEL`, so the buckets A2, I1, N1, A1, NO_F16 and WARP require it (it is removed from M1 and LLVMPIPE as redundant). The old comment said that it was left out only because DX12 lacked it, so this follows the plan. A device without clip distances (for example a Vulkan device without `shaderClipDistance`) now falls to the `default` bucket. The PR does not mention this fingerprinting-relevant change.
  2. [low] `naga/src/back/hlsl/writer.rs:93` `clip_distances_vectors` panics with `expect` if `clip_distances_high_name` is not set. Only `write_interface_struct` sets it, and all users get members from that function, so this is correct today. The coupling is implicit.
  3. [low] The test input `clip-distances.wgsl` gets a second entry point, so the SPIR-V, GLSL, MSL and WGSL snapshots of that test change too. This is expected.
  4. [low] Agent disclosure: "created by an Agent" is checked; "description written by an Agent" is not checked. The LLM section says "Entirely LLM generated". "I self-reviewed and fully understand this PR" is checked.
- **To land:** member review (ErichDonGubler requested); a sign-off on the limit-bucket change.
- **Move-along action:** Ping ErichDonGubler for the requested review; ask the limit-bucket owner to confirm the `UPLEVEL` change.
- **Depth:** full

#### [#11064](https://github.com/gfx-rs/wgpu/issues/11064): feat(gles, glsl-out): Support `clip-distances` on WebGL2 ([@JMS55](https://github.com/JMS55))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; The diff is about 40 lines of code, and WebGL2 with `WEBGL_clip_cull_distance` is a niche target.
- **Waiting on:** maintainer. Review requested from ErichDonGubler on 2026-11-21. No review yet.
- **Last activity:** 2026-11-27, JMS55, merged trunk into the branch.
- **Approvals:** none.
- **CI:** green.
- **Summary:** Reports `Features::CLIP_DISTANCES` on WebGL2 when the browser has `WEBGL_clip_cull_distance`, and enables the extension (`get_extension` on wasm32, `emscripten_webgl_enable_extension` on Emscripten). The GLSL back end writes `#extension GL_ANGLE_clip_cull_distance : require` for WebGL targets, as the WebGL extension spec requires, and keeps `GL_EXT_clip_cull_distance` for native GLES. Adds GLSL ES snapshots and skips `glslangValidator` for GLSL files that contain `_clip_cull_distance`.
- **Findings:**
  1. [low] `naga/xtask/src/validate.rs:341` The skip is a substring match on the file contents, not a list of files. Any future GLSL ES snapshot with clip distances is silently not validated. The comment says that glslang does not support GLSL ES clip distances under any extension name. I did not check that claim.
  2. [low] No test runs on a browser that has `WEBGL_clip_cull_distance`. I did not check if the `Test WebAssembly` CI job runs the `clip_distances` GPU test on WebGL2. The GLSL output and the feature detection are not tested at runtime.
  3. [low] `wgpu-hal/src/gles/adapter.rs:524` On wasm32, glow enables all supported extensions when it creates the context (see the `WEBGL_debug_renderer_info` comment at line 213), so the explicit `get_extension` call is probably redundant. It is harmless.
  4. [low] Agent disclosure: "created by an Agent" is checked; "description written by an Agent" is not checked. The LLM section says "Entirely LLM generated".
- **To land:** member review (ErichDonGubler requested).
- **Move-along action:** Ping ErichDonGubler; ask the author for a manual browser check (Chrome has the extension) if no CI job covers it.
- **Depth:** full

#### [#11069](https://github.com/gfx-rs/wgpu/issues/11069): [dx12] Free intermediate copy buffers through the allocator ([@fxOne](https://github.com/fxOne))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-25.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance high; The fix is 15 lines with a regression test, and it stops an unbounded GPU memory leak on the default Windows back end for each buffer/texture copy at an unaligned offset.
- **Waiting on:** a maintainer, since 2026-11-21. No maintainer replied.
- **Last activity:** 2026-11-25, fxOne, added the regression test that atorcam102 (contributor) suggested.
- **Approvals:** none. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** green.
- **Summary:** On DX12, a buffer/texture copy at an offset that the device cannot copy from directly goes through an intermediate buffer that the encoder keeps in `intermediate_copy_bufs`. `reset_all` and `Drop` released the `ID3D12Resource` but never returned the gpu-allocator `Allocation`, so the heap space stayed in use until device destruction. The PR frees these buffers through `DeviceAllocationContext::free_resource` in both places. Fixes [#11068](https://github.com/gfx-rs/wgpu/issues/11068).
- **Findings:**
  1. [low] `wgpu-hal/src/dx12/command.rs:180` The fix is correct. The resources are freed at the same points as before (`reset_all` and `Drop`), so GPU lifetime does not change; only the allocation is now returned. `free_resource` also corrects the `buffer_memory` counter, which the test checks.
  2. [low] Without `unrestricted_buffer_texture_copy_pitch_supported`, the alignment is 512 bytes (`wgpu-hal/src/dx12/mod.rs:368`). On such adapters most offsets that are not multiples of 512 leak. With it, only offsets that are not multiples of 4 leak (the test uses offset 2).
  3. [low] `CHANGELOG.md` The entry links to issue [#11068](https://github.com/gfx-rs/wgpu/issues/11068), not to PR [#11069](https://github.com/gfx-rs/wgpu/issues/11069). Agent fix.
  4. [low] The PR body has no agent-disclosure section.
- **To land:** Agent fix: change the CHANGELOG link to the PR. Approve and queue.
- **Move-along action:** Approve.
- **Depth:** full

#### [#11071](https://github.com/gfx-rs/wgpu/issues/11071): [hal/dx12] Use native pointer alignment for pipeline stream subobjects ([@Clad3815](https://github.com/Clad3815))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-22.
- **Waiting:** 8 days, since 2026-11-22 (author pushed after the last review contact). Last review contact: 2026-11-22, sagudev, review commented.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; The code change is one line and correct, but it affects only 32-bit Windows, and the PR is fully agentic.
- **Waiting on:** a maintainer, since 2026-11-22 (author reply to sagudev). A maintainer must also decide how to treat a fully agentic PR.
- **Last activity:** 2026-11-22, Clad3815, restored the synthetic test as sagudev asked and replied to both threads.
- **Approvals:** none. sagudev (collaborator) commented. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** green. CI has no i686 target, so CI does not run the new test on 32-bit.
- **Summary:** `RenderPipelineStateStream::add_object` aligned each subobject to 8 bytes. The D3D12 SDK (`alignas(void*)`) aligns it to the pointer size, which is 4 on i686. The PR uses `align_of::<*const c_void>()`, so the x64 layout does not change and the i686 layout matches the SDK. It adds a test with SAMPLE_DESC, FLAGS and PS subobjects with the SDK offsets for both pointer widths.
- **UB before and after:**
  - x64: the layout is the same before and after (pointer alignment is 8).
  - i686 before: the stream has 4 extra zero bytes after each payload that ends at 4 mod 8. The first is after BLEND (payload 12..340, `D3D12_BLEND_DESC` is 328 bytes). D3D12 reads the zero padding as a tag of type 0 (`ROOT_SIGNATURE`) and the next 4 bytes, the SAMPLE_MASK tag (9), as the root signature pointer. The author saw `E_INVALIDARG`. If D3D12 reads that pointer before it rejects the duplicate subobject, this is a wild pointer read in the driver runtime, which safe API can reach on 32-bit Windows. I could not confirm which happens. From code.
  - i686 after: the layout matches the SDK. No payload type in the stream has 8-byte alignment on i686, so no struct-end padding differs from the SDK.
  - Before and after, all targets: see finding 1.
- **Findings:**
  1. [medium] `wgpu-hal/src/dx12/pipeline_desc.rs:147` (unchanged by the PR) `add_object` makes a `&[u8]` over the bytes of `object` with `slice::from_raw_parts`. Several payload types have padding bytes: `D3D12_RENDER_TARGET_BLEND_DESC` (3 bytes at the end, inside `D3D12_BLEND_DESC`) on all targets, and `D3D12_INPUT_LAYOUT_DESC`, `D3D12_STREAM_OUTPUT_DESC` and `D3D12_VIEW_INSTANCING_DESC` on x64. Padding of a by-value copy is uninitialized, so reading it as `u8` is undefined behavior in the Rust abstract machine. It has no known effect in practice. This is a separate follow-up, not a blocker for this PR (for example a `Vec<MaybeUninit<u8>>` or `ptr::copy_nonoverlapping` into spare capacity). From code.
  2. [low] `wgpu-hal/src/dx12/pipeline_desc.rs:120` (unchanged) The stream is a `Vec<u8>`, which has alignment 1 by type. D3D12 reads pointers from it. The Windows heap gives 8- or 16-byte alignment in practice.
  3. [low] Policy: the boxes "automatically created by an Agent" and "description automatically written by an Agent" are checked, and "I self-reviewed and fully understand this PR" is not checked. The body says Codex prepared the code, ran the checks and wrote the description at the request of the account owner. The repository does not allow fully agentic PRs.
- **To land:** A maintainer decides on the policy question (take the one-line fix as a maintainer, or ask the author to vouch for it). Then approve and squash.
- **Move-along action:** Decide on the agent policy for this PR; the code itself can land.
- **Depth:** full

#### [#11130](https://github.com/gfx-rs/wgpu/issues/11130): hal(dx12): separate transient and general suballocation pools ([@simzy39](https://github.com/simzy39))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-28.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It is a memory-use improvement that needs a design decision on two pools for DX12, and no user bug depends on it.
- **Waiting on:** a maintainer, since 2026-11-26. No maintainer replied.
- **Last activity:** 2026-11-29, simzy39, edited the description (single commit 219e80584, 2026-11-28).
- **Approvals:** none. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** green.
- **Summary:** DX12 gets a second gpu-allocator instance for `MemoryFlags::TRANSIENT` allocations (staging buffers, compactable BLAS), as Vulkan already has. Each placed `Allocation` records its pool, frees go to that pool, and `generate_report` merges the two reports with corrected allocation ranges. `AllocationSizes::transient()` now rounds the quartered minimum up to a multiple of 4 MiB with a 4 MiB floor. The transient-memory GPU test runs on DX12 too. Part of [#9818](https://github.com/gfx-rs/wgpu/issues/9818).
- **Findings:**
  1. [low] `wgpu-hal/src/lib.rs:507` `transient()` is shared with Vulkan (`wgpu-hal/src/vulkan/memory.rs:65`). The description says the PR touches only DX12 code, but this change also changes the values that Vulkan gives to gpu-allocator (for `MemoryUsage`: device 2 MiB to 4 MiB, host 1 MiB to 4 MiB). gpu-allocator clamps to 4 MiB already, so the effective Vulkan sizes do not change. The description must say this.
  2. [low] `tests/tests/wgpu-gpu/transient_memory.rs:109` The test requires new allocator blocks. On Intel Iris Xe, `suballocation_supported` is false (`wgpu-hal/src/dx12/adapter.rs:545`) and all resources are committed, so the report has no blocks and the test fails. It needs a skip for that case.
  3. [low] The checked measurements are from an earlier revision (`22827ee2`); the later contention numbers have no published data. The description says this.
  4. [low] Policy: "I self-reviewed and fully understand this PR" is not checked. The description was written by an agent; Codex, Claude Code, Muse Wonder and Grok helped.
  5. [low] No CHANGELOG entry. A change in DX12 memory use is probably not user-visible enough for one.
- **To land:** Maintainer decision on two pools for DX12. Author checks the self-review box (or explains), fixes the test for adapters without suballocation, and corrects the description about Vulkan. Rebase after [#11152](https://github.com/gfx-rs/wgpu/issues/11152) or before it (see dependencies).
- **Move-along action:** Post the decision on the two-pool design.
- **Depth:** full

#### [#11137](https://github.com/gfx-rs/wgpu/issues/11137): fix(gles): honor indefinite fence waits ([@woolsen](https://github.com/woolsen))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 3 days, since 2026-11-27 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer (first review). No maintainer has replied.
- **Last activity:** 2026-11-27, woolsen, pushed the revised commit eceda7a with unit tests and posted a summary.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** glow's `client_wait_sync` takes an `i32` timeout, so the GLES `Device::wait(None)` waited at most about 2.1 s. On a timeout or `WAIT_FAILED`, `wait` returned `Ok(false)`. `take_presentation` calls `maintain(wait_indefinitely())` and has `unreachable!` for `Timeout` (`wgpu-core/src/instance.rs:903`), so a slow GL fence panics in safe API on trunk; on 30.0.x it shows as `GpuWaitTimeout` from `Surface::configure`. The PR waits in 500 ms chunks until the deadline (forever for `None`), takes the context lock once per chunk (the WGL lock panics after 1 s), and reports `WAIT_FAILED`, unknown statuses, a missing fence and an unsatisfied `AutoFinish` value as `DeviceError::Unexpected`. Fixes [#11136](https://github.com/gfx-rs/wgpu/issues/11136).
- **Findings:**
  1. [medium] `wgpu-hal/src/gles/fence.rs:141`, `:161`, `:189` from code: four paths that returned `Ok(false)` now return `DeviceError::Unexpected`, which wgpu-core turns into device loss. I checked the "fence never submitted" path for a race: `signal`, `maintain` and `get_latest` change `pending` and `last_completed` only under the context lock, and `wait` reads both under the same lock in each chunk, and wgpu-core waits only up to `last_successful_submission_index`, which advances after the hal submit. So these paths are reached only by a real bookkeeping bug or a failed driver call. The risk is a driver that returns `WAIT_FAILED` transiently; such a device is now lost instead of timing out. The description states this.
  2. [low] No changelog entry. The fix is user-visible (a panic and `GpuWaitTimeout` on the GL back end).
  3. [low] The tests cover only the chunk arithmetic; no GPU test. The author reports a manual reproduction on Intel Arc 140T with WGL, before and after.
  4. [low] Process: no checklist. "LLM Use?" says an AI assistant drafted it and the author reviewed the diff and reproduced the failure and the fix.
- **To land:** add a changelog line; one member review.
- **Move-along action:** review it and ask the author for the changelog line.
- **Release:** effort low; importance normal; A contained hal change with tests that removes a safe-API panic on the GL back end, which few users run on desktop.
- **Depth:** full

#### [#11152](https://github.com/gfx-rs/wgpu/issues/11152): hal(dx12): return allocations when resource creation fails ([@simzy39](https://github.com/simzy39))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI red (2 failed); last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; The leak happens only on rare resource-creation failures that wgpu-core validation mostly prevents, and the PR has red CI and a large hand-built test fixture.
- **Waiting on:** the author, to fix the test that fails in CI.
- **Last activity:** 2026-11-29, simzy39, force-pushed 6973bf279.
- **Approvals:** none. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** red. "Test Windows x86_64 (attempt 1)" fails, and "Test Windows x86_64" fails because attempt 1 failed. The PR caused it: `dx12::suballocation::warp_resource_tests::placed_native_rejection_releases_the_reservation` panics at `wgpu-hal/src/auxil/dxgi/result.rs:22` ("Placed texture creation failed: The parameter is incorrect"). CI enables `internal_error_panic`, so `into_device_result` panics on `E_INVALIDARG` before the test can check for `DeviceError::Unexpected`.
- **Summary:** Placed buffer, texture and acceleration-structure creation reserve a gpu-allocator allocation before `CreatePlacedResource`. A failed native call, a success without a resource, or a failed `SetName` returned early and leaked that allocation. The PR returns the allocation on all three paths: `finish_resource_creation` handles the native call, and `release_failed` handles `SetName`. Memory counters change only after full success. It adds three helper unit tests and two WARP tests. Fixes [#11142](https://github.com/gfx-rs/wgpu/issues/11142).
- **Findings:**
  1. [high] `wgpu-hal/src/dx12/warp_resource_tests.rs` The WARP rejection test fails in CI with `internal_error_panic` (see CI). It must not depend on a native error path that panics under that feature, or it must be gated on the feature. From CI log.
  2. [medium] `wgpu-hal/src/dx12/warp_resource_tests.rs` The 297-line fixture builds `DeviceShared` and `PrivateCapabilities` by hand. Each new field in those structs breaks it. A maintainer must decide if this cost is acceptable, or if a GPU test through the public API is better. From code.
  3. [low] `wgpu-hal/src/dx12/suballocation.rs:719` uses `#[path = "warp_resource_tests.rs"]`. The file can go in `dx12/suballocation/` as a plain module.
  4. [low] The description says all three paths go through one helper, but `SetName` uses a second helper, `release_failed` (`suballocation.rs:185`).
  5. [low] Policy: "I self-reviewed and fully understand this PR" is not checked. The description was written by an agent; Codex, Claude Code, Muse Wonder and Grok helped.
- **To land:** Fix the CI failure. Remove `#[path]`. Decide on the test fixture. Rebase against [#11130](https://github.com/gfx-rs/wgpu/issues/11130) if that lands first.
- **Move-along action:** Ask the author to fix the test under `internal_error_panic` and to make the fixture smaller.
- **Depth:** full

#### [#11153](https://github.com/gfx-rs/wgpu/issues/11153): tests: accept usable Suboptimal frames after surface reconfiguration ([@simzy39](https://github.com/simzy39))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-28.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; It is a four-line test fix for one adapter (Intel Arc on Vulkan) that CI does not hit.
- **Waiting on:** a maintainer, since 2026-11-28. No maintainer replied.
- **Last activity:** 2026-11-29, simzy39, edited the description.
- **Approvals:** none. A member approval is necessary (`REVIEW_REQUIRED`).
- **CI:** green.
- **Summary:** The `surface_configure` test panicked on `CurrentSurfaceTexture::Suboptimal`, which the API documents as a usable texture (`wgpu/src/api/surface_texture.rs:53`). On Windows/Vulkan/Intel Arc the test stopped before the render and present part of the [#10410](https://github.com/gfx-rs/wgpu/issues/10410) regression. The test now accepts `Success` or `Suboptimal`. Fixes [#11150](https://github.com/gfx-rs/wgpu/issues/11150).
- **Findings:**
  1. [low] Policy: "I self-reviewed and fully understand this PR" is not checked. The description was written by an agent.
- **To land:** Approve and squash.
- **Move-along action:** Approve.
- **Depth:** full

#### [#11167](https://github.com/gfx-rs/wgpu/issues/11167): gles/egl: request the newest desktop GL version ([@tobdub](https://github.com/tobdub))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Close
- **Waiting on:** maintainer (choose between this PR and [#11062](https://github.com/gfx-rs/wgpu/issues/11062)). The author wrote "Feel free to close this unless you prefer the smaller change."
- **Last activity:** 2026-11-29, tobdub, edited the description to point at [#11062](https://github.com/gfx-rs/wgpu/issues/11062).
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** On EGL, ask for desktop GL 4.6 down to 3.3 and take the first context the driver grants, then fall back to GLES as before. This matches WGL ([#10554](https://github.com/gfx-rs/wgpu/issues/10554)). On an NVIDIA Jetson with Wayland, the context changes from 3.3 to 4.6.
- **Findings:**
  1. [medium] This is the same change as the second commit of [#11062](https://github.com/gfx-rs/wgpu/issues/11062) (same version list, same place in `egl.rs`), and the two PRs conflict. [#11062](https://github.com/gfx-rs/wgpu/issues/11062) has a changelog entry and logs each failed version; this PR has neither.
  2. [low] `wgpu-hal/src/gles/egl.rs:621` the `fold` over `GL_VERSIONS[1..]` is harder to read than the plain loop in [#11062](https://github.com/gfx-rs/wgpu/issues/11062) or `find_map` in `wgl.rs`. The robustness note of [#11062](https://github.com/gfx-rs/wgpu/issues/11062) finding 4 applies here too.
  3. [low] Process: the checklist has no agent-disclosure lines. "LLM Use?" says Claude Code (Claude Opus 5.5) drafted and tested the change.
- **To land:** none if [#11062](https://github.com/gfx-rs/wgpu/issues/11062) lands. If the maintainer wants the change split from [#11062](https://github.com/gfx-rs/wgpu/issues/11062), add a changelog line and land this PR instead of [#11062](https://github.com/gfx-rs/wgpu/issues/11062)'s second commit.
- **Move-along action:** close in favor of [#11062](https://github.com/gfx-rs/wgpu/issues/11062), with thanks; the author offered this.
- **Release:** effort low; importance low; It duplicates [#11062](https://github.com/gfx-rs/wgpu/issues/11062).
- **Depth:** full

#### [#11181](https://github.com/gfx-rs/wgpu/issues/11181): gles/egl: request EGL_BACK_BUFFER for Wayland windows ([@tobdub](https://github.com/tobdub))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer (first review, and the author asks if the change should apply to all platforms).
- **Last activity:** 2026-11-30, tobdub, opened the PR.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** wgpu asks for `EGL_RENDER_BUFFER = EGL_SINGLE_BUFFER` for Linux window surfaces. NVIDIA's egl-wayland 1.x accepts only `EGL_BACK_BUFFER`, so `eglCreateWindowSurface` fails with `EGL_BAD_ATTRIBUTE`. The PR asks for `EGL_BACK_BUFFER` for Wayland, as wgpu does on Android, Windows, macOS and ANGLE. Tested with [#11062](https://github.com/gfx-rs/wgpu/issues/11062) on an NVIDIA Jetson with Weston: it presents at 60 Hz.
- **Findings:**
  1. [low] `wgpu-hal/src/gles/egl.rs:1398` from code: the present path draws to `glow::BACK` and calls `eglSwapBuffers` (`egl.rs`, `Surface::present`), which needs a back-buffered surface. So `EGL_BACK_BUFFER` matches what present does, and it is the EGL default for window surfaces. The comment above the attribute ("We don't want any of the buffering done by the driver") does not describe this.
  2. [low] No changelog entry for a user-visible fix.
  3. [low] Only NVIDIA on Wayland is tested; Mesa on Wayland is not. The author offers to apply `EGL_BACK_BUFFER` on all platforms. That is a maintainer decision.
  4. [low] Process: the checklist has no agent-disclosure lines. "LLM Use?" says Claude Code (Claude Opus 5.5) drafted and tested it.
- **To land:** add a changelog line; decide Wayland only or all platforms; land with [#11062](https://github.com/gfx-rs/wgpu/issues/11062).
- **Move-along action:** answer the author's question (Wayland only is the smaller risk) and ask for a changelog line.
- **Release:** effort low; importance normal; A one-line change that [#11062](https://github.com/gfx-rs/wgpu/issues/11062) needs to present on NVIDIA with Wayland.
- **Depth:** full

## Core and API

#### [#8653](https://github.com/gfx-rs/wgpu/issues/8653): Texture format testing ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-22.
- **Waiting:** 97 days, since 2026-08-25 (author pushed after the last review contact). Last review contact: 2026-08-14, cwfitzgerald, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort high; importance normal; It is a 1440-line change across wgpu-types, naga and three HAL backends that needs a careful multi-backend review and a rebase, and it fixes real but niche format-capability bugs.
- **Waiting on:** maintainer (cwfitzgerald, assigned and requested; ErichDonGubler, requested). The author did the history cleanup that cwfitzgerald asked for on 2026-06-26 and marked the PR ready on 2026-11-21. Then a rebase.
- **Last activity:** 2026-11-22, inner-daemons, force-pushed the restructured branch. No comments after 2026-08-14.
- **Approvals:** none. ErichDonGubler requested changes on 2025-12-11 (GitHub `reviewDecision` is `CHANGES_REQUESTED`).
- **CI:** green (66 success). The WARP adapter is skipped because it runs out of memory on the test matrix.
- **Summary:** Adds GPU tests that check each texture format works as the adapter claims (render, resolve, storage, copy, 3D, array, multisample), and 12 fixes for the failures that they found. The branch has the requested shape: 12 fix commits, each with its own CHANGELOG entry, then one test commit and one commit that enables 4 CTS selectors. Fixes: no multisample claim for 16-bit norm formats; Vulkan reports MSAA and resolve only for attachment formats; Metal sets `PixelFormatView` for compressed textures with view formats (ETC2 sRGB views); `P010` requires `TEXTURE_FORMAT_16BIT_NORM`; GLES does not expose `TEXTURE_COMPRESSION_BC_SLICED_3D`; GLES multisampled textures; GLES copies of compressed, multisampled and depth/stencil textures (`glCopyImageSubData`, or a blit); Vulkan `STORAGE_ATOMIC` only for R32/R64 integer formats; a render target byte cost for `Rgb9e5Ufloat` (a panic fix); no guaranteed `TEXTURE_BINDING` for `R64Uint`; naga MSL and GLSL array index for arrayed texture atomics; no Vulkan storage read for `Bgra8Unorm`. Closes [#8646](https://github.com/gfx-rs/wgpu/issues/8646).
- **Findings:**
  1. [medium] Breaking changes for users. `P010` now needs `TEXTURE_FORMAT_16BIT_NORM` (`wgpu-types/src/texture/format.rs:883`). Vulkan exposes `TEXTURE_FORMAT_P010` and `TEXTURE_FORMAT_16BIT_NORM` separately (`wgpu-hal/src/vulkan/adapter.rs:991, 1168`), so on a device without 16-bit norm, `P010` stops being usable. Without the feature its plane views could not be used before either. `R64Uint` loses guaranteed `TEXTURE_BINDING`, so code that samples it without `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` now fails validation. Both are correct, and both have CHANGELOG entries, but the entries do not say they are breaking. From code.
  2. [medium] The description says "Squash". A squash merge removes the one-fix-per-commit history that cwfitzgerald asked for. Merge it with rebase.
  3. [low] `wgpu-hal/src/gles/queue.rs` (commit `62d1f6770`) The depth/stencil blit path detaches all color attachments on the copy and draw FBOs for each copy, and rebinds `DRAW_FRAMEBUFFER` to `draw_fbo` after. This is correct but adds state work on each depth copy on WebGL2 and GLES 3.0/3.1, where `glCopyImageSubData` is not available. From code.
  4. [low] ErichDonGubler's CHANGES_REQUESTED (2025-12-11) was about new public API. The current diff adds no public API; the tests use the existing `exhaust` feature of `wgpu-types`. His review is stale but still blocks the GitHub review decision.
  5. [low] PR template: an old template, with no agent-disclosure lines. The description says that the LLM wrote the fixes, and that the author wrote the tests and reviewed every fix.
- **To land:** a rebase; a review of the 12 fix commits (each is small, except `e396bf414` Vulkan MSAA and `62d1f6770` GLES copies); a CHANGELOG note that the `P010` and `R64Uint` changes are breaking; dismiss or refresh Erich's old review; merge with rebase, not squash.
- **Move-along action:** Review the fix commits one by one, and ask Erich to dismiss his 2025 review or re-review.
- **Depth:** targeted (read all 12 fix commits in full, the CTS list change, and the test generator macro. Skimmed the 951-line test file `tests/tests/wgpu-gpu/texture_format/mod.rs` and the naga snapshots.)

#### [#10098](https://github.com/gfx-rs/wgpu/issues/10098): Add immediates support to WebGPU and remove `Features::IMMEDIATES` ([@beicause](https://github.com/beicause))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-09-18.
- **Waiting:** 73 days, since 2026-09-18 (no author action after the last review contact). Last review contact: 2026-09-18, cwfitzgerald, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance low; It removes a feature that the maintainer asked to keep; the author is inactive.
- **Waiting on:** author (no activity since [@cwfitzgerald](https://github.com/cwfitzgerald)'s 2026-09-18 comment asking to keep `Features::IMMEDIATES`. [@cwfitzgerald](https://github.com/cwfitzgerald) and [@inner-daemons](https://github.com/inner-daemons) have CHANGES_REQUESTED. The author invited [@czoli1976](https://github.com/czoli1976) to open a follow-up PR, but none exists yet.)
- **CI:** green, but stale (base from August 2026; probably conflicts with trunk now)
- **Summary:** Forwards `set_immediates` to the browser on the WebGPU backend. Removes `Features::IMMEDIATES` and `naga::valid::Capabilities::IMMEDIATES` everywhere, and renumbers the WebGPU feature bits.
- **Findings:**
  1. [high] Scope does not match the maintainer's direction. The maintainer asked to keep `Features::IMMEDIATES`, and so the naga capability and the bit table too. On the web, set the feature only when `setImmediates` exists. The PR still removes the feature in about 40 files, including naga validation, a crate that handles untrusted input.
  2. [high] `wgpu/src/backend/webgpu.rs:895, 2285-2309` The WebGPU path does not work end to end. `max_immediate_size` is hard-coded to `wgt::Limits::default()` instead of being read from the browser's `maxImmediateSize`. `create_pipeline_layout` does not forward `immediate_size` as `immediateSize`. So the browser's layout always has 0 immediate bytes, and every `setImmediates` call fails validation there.
  3. [medium] `wgpu/src/backend/webgpu.rs:3550, 3693, 3986` `set_immediates_with_u8_slice(...).unwrap()` panics on a browser without `setImmediates` (Firefox, Safari, older Chrome). Today this is a clear panic message. After this PR, it is an unwrap of a JS TypeError, and the feature check that would stop it is gone.
  4. [medium] `wgpu/src/backend/webgpu/webgpu_sys/gen_Gpu{Compute,Render}PassEncoder.rs`, `gen_GpuRenderBundleEncoder.rs` The vendored generated files are edited by hand. The upstream fix is in wasm-bindgen 0.2.128, so re-vendor with `cargo xtask vendor-web-sys` instead (unresolved thread from [@cwfitzgerald](https://github.com/cwfitzgerald)).
  5. [low] `wgpu-types/src/features.rs` If any feature bit is removed later, leave a hole instead of renumbering ([@inner-daemons](https://github.com/inner-daemons)'s unresolved thread).
- **To land:** Rewrite to the requested shape: keep `Features::IMMEDIATES`; report it on the web when `setImmediates` exists; read `maxImmediateSize` when present; forward `immediateSize` on the pipeline layout; implement the three `set_immediates`; re-vendor `webgpu_sys`; drop all removal changes. Given that the author handed off, it may be simpler to close this in favor of [@czoli1976](https://github.com/czoli1976)'s follow-up.
- **Depth:** targeted (read the WebGPU backend, core and CHANGELOG diffs, and the review discussion. Did not read the naga/test mechanical removals, because the maintainer already asked for them to be reverted.)

#### [#10438](https://github.com/gfx-rs/wgpu/issues/10438): Add `create_render_pipeline_async` and `create_compute_pipeline_async` to `Device` ([@abdymazhit](https://github.com/abdymazhit))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-23.
- **Waiting:** 57 days, since 2026-10-04 (author pushed after the last review contact). Last review contact: 2026-10-04, sagudev, review approved.
- **Verdict:** Land as is (after a maintainer sign-off on the API shape)
- **Release:** effort medium; importance normal; The code is ready and the push of 2026-11-24 is only a rebase, but the PR adds a permanent public API that needs a decision, and it is a feature for web users that does not fix a bug.
- **Waiting on:** maintainer (cwfitzgerald, assigned). The author asked cwfitzgerald for a review on 2026-10-24. The design decision in finding 1 is open.
- **Last activity:** 2026-11-24, abdymazhit, force-pushed a rebase onto trunk. The last comment is from 2026-10-24.
- **Approvals:** sagudev (collaborator, 2026-10-04). GitHub `reviewDecision` is `REVIEW_REQUIRED`, so a member approval is necessary.
- **CI:** green (66 success, 2 neutral, 1 skipped). CI does not run the WebGPU backend. The author tested the WebGPU path by hand in Chrome. Two downstream users (maxcelar, DanielKillenberger) report that they use it in production.
- **Summary:** Adds `Device::create_render_pipeline_async` and `Device::create_compute_pipeline_async`, which return `impl Future<Output = Result<_, wgpu::Error>>`. On WebGPU they call `create*PipelineAsync()` and map `GPUPipelineError` to `Error::Validation` or `Error::Internal`. On wgpu-core they call `create_*_pipeline_or_error` and return a future that is already resolved. `DeviceInterface` gets two new required methods (breaking for custom backends; the CHANGELOG says this). `GPUPipelineError` is vendored into `webgpu_sys`. Resolves [#3794](https://github.com/gfx-rs/wgpu/issues/3794).
- **Findings:**
  1. [medium] API decision for the maintainer. On native, `*_async` creates the pipeline before it returns. Errors go to the `Err` of the future, not to the error scopes. This is different from all other creation calls, but it agrees with the WebGPU spec (errors reject the promise; device loss resolves to an invalid pipeline). The name and signature are permanent, and a later native background compile must fit behind them. It needs explicit sign-off.
  2. [low] `wgpu-core/src/device/resource.rs:4559-4580, 4724-4744` `create_*_pipeline_or_error` now writes trace actions, an `api_log!` line, a profiling scope and the "Shader translation error" log. Firefox (`wgpu-core-remote/src/global/device.rs:996, 1103`) and Deno (`deno_webgpu/device.rs:559, 599`) call these functions, so their traces and logs change. A failed pipeline is not written to the trace on this path. This is consistent, because `wgpu-core-remote` assigns an id only on success (from code).
  3. [low] `wgpu/src/backend/wgpu_core.rs`, `wgpu/src/backend/webgpu.rs` About 250 lines move the descriptor mapping into helpers (`with_render_pipeline_descriptor`, `map_compute_pipeline_descriptor`). The maintainer prefers code motion in a separate commit. The PR is one commit.
  4. [low] `tests/tests/wgpu-gpu/pipeline.rs` The positive tests check only that a draw or dispatch with the new pipeline gives no validation error. They do not read back output. The error-path and device-lost tests are good.
  - `git range-diff` of the old head `8869ac63d` and the new head `af1c7803b`: the changes are rebase context, plus `texture_binding_view_dimension: None` in a test descriptor.
- **To land:** maintainer sign-off on the API shape; a member approval. Optional: split the descriptor-mapping move into its own commit. Optional: tell Firefox people (ErichDonGubler, jimblandy) about the new trace and log output of `create_*_pipeline_or_error`.
- **Move-along action:** Decide on the `Result`-returning async API shape. If you accept it, approve.
- **Depth:** targeted (read the public API, dispatch, wgpu-core and wgpu-core backend diffs in full, and the `wgpu-core-remote` callers. Checked the 2026-11-24 push with `git range-diff`. Skimmed the WebGPU backend, which is mostly code motion. Did not read the vendored `webgpu_sys` files.)

#### [#10591](https://github.com/gfx-rs/wgpu/issues/10591): [core] avoid allocation for single-region texture copies ([@pbkx](https://github.com/pbkx))
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-20.
- **Waiting:** 10 days, since 2026-11-20 (no author action after the last review contact). Last review contact: 2026-11-20, cwfitzgerald, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; One maintainer decision (is the micro-optimization wanted, with numbers) plus a one-line simplification and a rebase; the gain is a small encoding cost.
- **Waiting on:** author (pbkx). cwfitzgerald asked on 2026-11-20 for wall-clock numbers. The author has not answered. The old question, whether the change is wanted, depends on those numbers.
- **Last activity:** 2026-11-20, cwfitzgerald (assigned), comment: asks for numbers beyond the allocation count, because SmallVec optimizations are hit or miss for wall time. The last author commit is from 2026-10-12.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** green
- **Summary:** In `copy_texture_to_texture`, collects the hal copy regions into a `SmallVec<[TextureCopy; 1]>`, so a single-region copy does not allocate. Adds a 2D variant of the copy readback test, a "single slice" case, and a "Texture Copy Encoding" benchmark.
- **Findings:**
  1. [medium] `wgpu-core/src/command/transfer.rs:1669` The `regions.len() == 1` branch is not necessary. `regions` is a `Map<Range>` with an exact size hint, so `regions.collect::<SmallVec<[_; 1]>>()` alone stays inline for one region and makes one exact heap allocation for more than one. The `Vec` + `.into()` arms do the same thing in a longer way. The depth-stencil and planar arms could also collect straight into the `SmallVec`. This makes the diff one line.
  2. [low] `benches/benches/wgpu-benchmark/transfer.rs` The new benchmark measures only encoding cost of 1000 copies of a 4x4 texture. A reviewer called it pointless. It adds a file that someone must maintain for a micro-optimization. This benchmark is the likely source for the numbers that cwfitzgerald asks for. Decide if it stays.
  3. [low] Correctness is fine: the region order is the same as before, and the hal call takes `&regions` as a slice in both cases. The new 2D test case is the only test that exercises the single-region path on a non-3D texture (3D always has `array_layer_count == 1`).
- **To land:** the author gives wall-clock numbers. If the maintainer still wants it: simplify to a single `SmallVec` collect, drop the benchmark or agree to keep it, and rebase. CHANGELOG not needed (internal perf).
- **Move-along action:** none until the author answers. If no numbers come, close the PR.
- **Depth:** full (2026-11-06). Not re-reviewed on 2026-11-30 (no new code).

#### [#10812](https://github.com/gfx-rs/wgpu/issues/10812): [core] Add child texture concept that shares underlying data and subsets TextureUsage ([@sagudev](https://github.com/sagudev))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-02.
- **Waiting:** 28 days, since 2026-11-02 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance normal; It has a high finding (shared clear views) and conflicts.
- **Waiting on:** teoxoy (assigned on 11-09; no review yet). The author must fix the high finding.
- **Last activity:** 2026-11-09, teoxoy, assigned themself. 4 days. The only commit is `050417d3` from 2026-11-02.
- **Approvals:** none
- **CI:** green (old run); has conflicts
- **Summary:** Adds `Texture::create_child_texture` (wgpu-core only), which makes a texture handle with `TextureInner::Child { parent }`. The child has a subset of the parent's usage and shares the init tracker, tracking index, clear mode, views and bind groups through five `Arc`s.
- **Findings:** unchanged. No commit since the old review, so the confirmed high finding is still present.
- **To land:** fix clear-view ownership (for example one `Arc<TextureShared>` that destroys the HAL objects once), settle the design, add tests with render-attachment, depth and mixed parent/child usage, resolve the conflicts.
- **Move-along action:** ping teoxoy to post the design feedback, starting with the double-free (old finding 1).
- **Depth:** status only

#### [#10821](https://github.com/gfx-rs/wgpu/issues/10821): Release the acquired surface texture when the device is lost ([@KanikaBreed](https://github.com/KanikaBreed))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-09.
- **Waiting:** 21 days, since 2026-11-09 (no author action after the last review contact). Last review contact: 2026-11-09, inner-daemons, review approved.
- **Verdict:** Needs a bit of work (leaning to close)
- **Release:** effort medium; importance low; Trunk already releases the texture; the open question has no answer.
- **Waiting on:** author (sagudev's [#10296](https://github.com/gfx-rs/wgpu/issues/10296) question from 11-03 is still unanswered).
- **Last activity:** 2026-11-09, inner-daemons, approved. 4 days. No author activity since 2026-11-03.
- **Approvals:** inner-daemons
- **CI:** green; mergeable
- **Summary:** In `Surface::present` and `Surface::discard`, if the device is lost, the PR drops `acquired_texture` before it returns the error.
- **Findings:**
  1. [medium] The approval does not answer the old concern. inner-daemons checked that the change is correct, and it is. The old concern is that the change is mostly not needed: on trunk, configure with a new device, unconfigure and `Surface` drop already release the texture. The only effect is an earlier release at a failing present or discard. sagudev's question (relation to [#10296](https://github.com/gfx-rs/wgpu/issues/10296)) and sagudev's proposal (unconditionally unconfigure on device loss) have no reply. The approval also does not resolve the third release style next to `destroy()` and `release_inner`.
  2. [low] There is no CHANGELOG entry. inner-daemons asked for one.
- **To land:** the author answers sagudev, or reworks to the unconditional-unconfigure approach. A CHANGELOG entry. If the author does not reply, close.
- **Move-along action:** decide with inner-daemons and sagudev whether the earlier release alone is worth a merge. If yes, ask for the CHANGELOG line and merge; if not, close.
- **Depth:** status only

#### [#10831](https://github.com/gfx-rs/wgpu/issues/10831): Fix truncated trace playback ([#1620](https://github.com/gfx-rs/wgpu/issues/1620)) ([@vatsanbalaji-ossagent](https://github.com/vatsanbalaji-ossagent))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, teoxoy, review commented.
- **Verdict:** Needs a bit of work. Policy question first.
- **Release:** effort medium; importance low; It needs a format change to the record separator, a rebase and a shorter changelog text, and it fixes trace replay after a crash (a debugging tool).
- **Waiting on:** author (vatsanbalaji-ossagent): switch to the record separator, shorten the changelog text, rebase. Two maintainers now agree on the record separator (andyleiserson proposed it; teoxoy agreed on 2026-11-30). The agent-account policy question has no answer.
- **Last activity:** 2026-11-30, teoxoy (MEMBER), review comment on `wgpu-core/src/device/trace/record.rs`: pretty printing is useful, he is ok with the record separator. 2026-11-26, the author said he will switch if the other maintainers agree, asked teoxoy and ErichDonGubler, and said he will use andyleiserson's changelog wording and fix the conflict.
- **Approvals:** none (teoxoy and andyleiserson left COMMENTED reviews; review decision REVIEW_REQUIRED)
- **CI:** green (66 pass, 1 skipped, 2 neutral); the PR has conflicts with trunk.
- **Summary:** `DiskTrace` writes one compact RON action per line and ends the file with `// End of trace`. `player::parse_trace` parses each line and skips an unparsable last line. The old list format is no longer readable.
- **Findings:** none recorded in this file. The format question (one action per line, or a record separator with pretty-printing) is settled in favor of the record separator by two maintainers. The other open items are in andyleiserson's review of 2026-11-19.
- **To land:** settle the agent-account policy; change the record format to the record separator with pretty-printing; rebase (conflicts); shorten the changelog text to match the final format.
- **Move-along action:** decide the agent-account question. Then ask the author to make the record-separator change.
- **Depth:** status only

#### [#10838](https://github.com/gfx-rs/wgpu/issues/10838): Fix sparse tlas instance indices ([@Vecvec](https://github.com/Vecvec))
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** ready; has conflicts; CI red (1 failed); last update 2026-11-14.
- **Waiting:** 26 days, since 2026-11-04 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; CI is red from a lavapipe crash in the new test, and one medium finding is open.
- **Waiting on:** author (CI is red from a lavapipe crash that the new test triggers). inner-daemons is a requested reviewer since 11-09.
- **Last activity:** 2026-11-12, Vecvec, pushed. 1 day.
- **Approvals:** none
- **CI:** red, caused by the PR's new test hitting a driver bug. `Test Linux x86_64`: `wgpu_gpu::ray_tracing::shader::sparse_instances_index_correct` is killed with SIGSEGV on Vulkan/llvmpipe. All other jobs pass. Mergeable.
- **Summary:** In a TLAS, each `None` slot before the last `Some` now becomes a null instance, so shader instance indices match the array index. The null instance uses BLAS handle 0 where the backend allows it (Vulkan; DX12 except WARP). On other backends (Metal, WARP) it uses a small BLAS that is built at device creation. The PR adds `Alignments::null_acceleration_structure_allowed` to hal.
- **Findings:**
  1. [medium] The new test segfaults lavapipe in CI. The crash is in Mesa, but any app that builds a sparse TLAS on an affected lavapipe version now crashes through safe API. Before merge, the test needs a skip or expected failure for llvmpipe until CI has a Mesa with MR 46145. Consider also a workaround for affected lavapipe versions. A rebase on the Mesa update is not enough, because the fix is not released yet.
  2. [medium] `wgpu-core/src/null_acceleration_structure.rs:43` The empty BLAS uses `device.zero_buffer` as its vertex buffer. The zero buffer is created with `COPY_SRC | COPY_DST` (plus `TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT` only for `EXPERIMENTAL_RAY_QUERY`, `device/resource.rs:612`) and is left in the `COPY_SRC` state. It never gets `BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT` usage, and no barrier moves it to that state before the build. This breaks the hal contract (wgpu-core must declare usages and place barriers). Reasoned from code. This path runs only on Metal and DX12 WARP, where the effect is probably small, and WARP CI passes. Add the BLAS-input usage when acceleration structures are enabled, and add a barrier.
  3. [low] `wgpu-core/src/null_acceleration_structure.rs:78` `NonZeroU64::new(build_scratch_size).expect(..)` still panics at device creation if a backend returns a scratch size of 0. With one triangle this is unlikely. `.max(1)` is cheaper than an argument.
  4. [low] `wgpu-core/src/command/ray_tracing.rs:288` Null instances use `mask: 0xff`. The author tried 0 first. On lavapipe, a 0 mask, a null AS and an empty AS all become "invalid" nodes, so the mask does not avoid the bug. 0xff is acceptable, because the null or empty BLAS has no hittable geometry.
- **To land:** skip or expect-fail the new test on llvmpipe. Fix the zero-buffer usage and barrier. Then a ray tracing review.
- **Move-along action:** ping author (skip the test on llvmpipe so CI is green; zero-buffer BLAS-input usage), then inner-daemons reviews.
- **Depth:** full for the new commits; targeted for the rest (test shader math and backend spec claims not re-checked)

#### [#10862](https://github.com/gfx-rs/wgpu/issues/10862): Reuse command buffer and pass trackers ([@VitaminCpp](https://github.com/VitaminCpp))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 15 days, since 2026-11-15 (author pushed after the last review contact). Last review contact: 2026-11-09, inner-daemons, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It needs a policy decision on the agent disclosure and a wgpu-core tracker-lifetime review, and the gain is performance only.
- **Waiting on:** maintainer decision on the agent disclosure; then inner-daemons (assignee and requested reviewer since 2026-11-09). cwfitzgerald is also an assignee since 2026-11-18.
- **Last activity:** 2026-11-29, matthargett (CONTRIBUTOR), comment: tested the tracker pool alone (backported to wgpu 30.0.1) on a Quest 1 / Adreno 540 Vulkan app. Stale frames dropped from 38, 38 and 43 (unpatched) to 35 and 31, and FPS was 59.25 and 59.40 against 59.20, 58.90 and 58.95. GPU time was the same. He calls it a small directional improvement and did not count allocations. The last author activity was 2026-11-15, VitaminCpp, rebase.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** green (66 pass, 1 skipped, 2 neutral) on the head of 2026-11-15.
- **Summary:** Adds a `TrackerPool` to `Device`. Command encoders, the pending-writes encoder, and the intermediate trackers of compute and ray tracing passes take a `Tracker` from the pool. The tracker goes back to the pool, cleared with its capacity kept, when the submission completes (`EncoderInFlight::release`) or the pass ends. This removes per-encoder allocations that scale with the device's resource count. A second commit fixes the Metal `HalCounters::query_sets` count for occlusion query sets.
- **Findings:**
  1. [low] The rebase of 2026-11-15 changed only the changelog context and added `texture_binding_view_dimension: None` to the `TextureDescriptor` in `tests/tests/wgpu-gpu/tracker_pool.rs` (checked with `git range-diff`).
  2. [low] Overlap with rowanG077's change (comment of 2026-11-14, linked commit on his fork, not a PR). `wgpu-core/src/track/metadata.rs:38-41` `ResourceMetadata::clear` sets both tables to length 0, so the next `set_size` writes `None` again up to the device's highest tracker index. Each reuse of a pooled tracker costs O(highest index), not O(members). rowanG077's version clears only the occupied slots and keeps the length. The author asks for it as a follow-up PR. This is only a performance matter; the pooled tracker is consistent either way.
  3. [low] The core change looks correct. All vectors are emptied, so a pooled tracker is consistent (size 0) and grows again through `allow_index`/`set_size`. `TextureStateSet::clear` also clears the `complex` map. `TrackerPool::release` drops the resource references before it takes the pool lock. Trackers on error paths are dropped, not returned, which costs only an allocation.
  4. [low] `wgpu-core/src/track/mod.rs:605` The pool has no cap, and pooled trackers never shrink. The pool keeps as many trackers as the peak number of encoders in flight, each sized to the highest tracker index. The author offers a cap. This is a maintainer decision.
  5. [low] The new `DEVICE_TRACKER_POOL` lock rank follows five ranks. I did not check each edge against the call paths. CI with lock validation passes.
  6. [low] Policy: both agent-disclosure boxes are checked. The LLM section says that Claude Code ported the author's prototype, wrote the tests and drafted the description, and that the author reviewed and edited it. The self-review box is checked. AGENTS.md does not allow fully agentic PRs, so the maintainers must decide if this is acceptable.
  7. [low] The Metal counter fix is a separate commit with its own changelog entry. The tracker change also has a changelog entry.
  8. [info] The benchmark of 2026-11-29 shows a small frame-delivery gain on one Quest 1 workload, with no allocation counts and no large FPS change. It does not settle the value of the change.
- **To land:** a maintainer decision on the agent disclosure; a review by inner-daemons. It changes tracker lifetimes in wgpu-core, so landing it after the release is safer.
- **Move-along action:** decide the agent-disclosure question, then let inner-daemons review. Ask rowanG077 to open his `clear` change as a PR on top of this one.
- **Depth:** targeted (2026-11-18: `git range-diff` against the 2026-11-13 head, plus `metadata.rs` for the overlap; core, hal and changelog were read in full on 2026-11-13). Not re-reviewed on 2026-11-30 (no new code).

#### [#11049](https://github.com/gfx-rs/wgpu/issues/11049): [core] Apply default feature level on features and limits ([@sagudev](https://github.com/sagudev))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI pending; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (no author action after the last review contact). Last review contact: 2026-11-30, teoxoy, review commented.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; The fix is small, but teoxoy and sagudev must agree how native-only limits interact with the raised WebGPU limits, and the change affects only spec conformance of `device.limits()`.
- **Waiting on:** sagudev, to answer teoxoy's 2026-11-30 comment on `max_buffers_and_acceleration_structures_per_shader_stage`.
- **Last activity:** 2026-11-30, teoxoy, inline review comment after the "fixup ordering" commit.
- **Approvals:** none (teoxoy assigned; two COMMENTED reviews).
- **CI:** pending on Mac and Windows CTS and test jobs at the time of the scan. No failures.
- **Summary:** Fixes [#11035](https://github.com/gfx-rs/wgpu/issues/11035). After `validate_device_descriptor` checks the requested limits against the adapter, the PR adds `CORE_FEATURES_AND_LIMITS` to the features and raises each WebGPU limit to at least the default, as the "a new device" algorithm of the WebGPU spec requires. Native-only limits keep the requested value. A new validation test (noop backend) checks the result for a request with `downlevel_webgl2_defaults()`.
- **Findings:**
  1. [medium, from code] `wgpu-core/src/instance.rs:1310` The WebGPU per-stage limits go up to the defaults (8 storage buffers, 12 uniform buffers, 8 vertex buffers), but the native limit `max_buffers_and_acceleration_structures_per_shader_stage` keeps the requested value (19 for `downlevel_webgl2_defaults()`, 24 for `downlevel_defaults()`). Outside strict compliance mode, `binding_model.rs:681` and `device/resource.rs:5276` check the sum against that limit. Thus a layout that obeys every reported WebGPU limit can fail. This is teoxoy's open concern. A fix can raise this limit to at least the sum of the raised limits, or apply the feature level only in strict compliance mode (teoxoy's first suggestion).
  2. [medium, from code] `wgpu-core/src/instance.rs:1310` `zero_native_only()` does not zero `max_non_sampler_bindings`, so the default 1_000_000 always wins over a lower request. The DX12 backend sizes its descriptor heap from this limit (`wgpu-hal/src/dx12/device.rs:118`). A native user who requests a smaller heap to save memory gets the full size.
  3. [low] No CHANGELOG entry. `Device::limits()` and `Device::features()` return different values for native users who request less than the defaults. This is user-visible.
  4. [low] The test covers only the noop adapter and one input. It does not cover an adapter without `CORE_FEATURES_AND_LIMITS` or a native-only limit above zero.
- **To land:** Settle finding 1 with teoxoy; decide on finding 2; add a CHANGELOG entry.
- **Move-along action:** ask sagudev to answer teoxoy's comment with a concrete rule for the native-only limits, and to include `max_non_sampler_bindings` in it.
- **Depth:** full

#### [#11067](https://github.com/gfx-rs/wgpu/issues/11067): tests: set acceleration structure limits in BLAS/TLAS OOM tests ([@a1x-an](https://github.com/a1x-an))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-21.
- **Waiting:** 9 days, since 2026-11-21 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A 6-line test-only change to two tests that CI does not run.
- **Waiting on:** maintainer (first review; no maintainer reply since it opened on 2026-11-21).
- **Last activity:** 2026-11-21, a1x-an, opened.
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** green (65 success, 2 neutral, 1 skipped). CI does not run the changed tests: `.config/nextest.toml` has `default-filter = "!test(~oom_test)"`.
- **Summary:** `BLAS_OOM_TEST` and `TLAS_OOM_TEST` in `tests/tests/wgpu-gpu/oom.rs` request no limits, so they get the test default `Limits::downlevel_webgl2_defaults()` (`tests/src/params.rs:49`), which has zero acceleration structure limits. The first `create_blas` or `create_tlas` then fails validation (too many geometries or instances), not with out-of-memory. The PR adds `.limits(Limits::default().using_minimum_supported_acceleration_structure_values())`, the same form as `ray_tracing/mod.rs:35`. The author ran both tests on an RTX 2080 Ti and an Intel Arc 140V, on Vulkan and DX12. LLM use: only to draft and translate the description; no agent boxes.
- **Findings:**
  1. [low] Checked: the new limits are large enough. `max_blas_geometry_count` and `max_tlas_instance_count` become 2^24 - 1 and `max_blas_primitive_count` 2^28 (`wgpu-types/src/limits.rs:832-834`); the tests use 1 geometry with 1024 * 1024 vertices and 1024 * 1024 instances.
  2. [low] The tests also now require `Limits::default()` in place of the WebGL2 downlevel limits. Every adapter with `EXPERIMENTAL_RAY_QUERY` meets them, so no test is skipped because of this.
- **To land:** member review and merge.
- **Move-along action:** review and merge (one file, 6 lines).
- **Depth:** full (6 lines).

#### [#11075](https://github.com/gfx-rs/wgpu/issues/11075): [hal] Don't reprocess overrides that wgpu-core already resolved ([@inner-daemons](https://github.com/inner-daemons))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-22.
- **Waiting:** 8 days, since 2026-11-22 (ready, no review contact). Last review contact: none.
- **Verdict:** Close
- **Release:** effort low; importance low; The change removes no work in practice, so the decision is only to close it.
- **Waiting on:** maintainer (no review yet).
- **Last activity:** 2026-11-22, inner-daemons, PR taken out of draft.
- **Approvals:** none
- **CI:** green
- **Summary:** Adds a public `overrides_resolved: bool` field to `wgpu_hal::NagaShader` and a `NagaShader::process_overrides` helper. The DX12, GLES, Metal and Vulkan backends skip `process_overrides` when the field is `true`. `StageCompiler::compile` sets it to `true`; all other constructors set it to `false`. The stated goal is to stop a second clone of the naga module. LLM use: "LLM found the issue, wrote the code"; the author says that he reviewed every line, but the "self-reviewed" box is not checked.
- **Findings:**
  1. [high, from code] `wgpu-hal/src/lib.rs:2700` The second `process_overrides` call does not clone. `process_overrides` returns `Cow::Borrowed` when the module has at most one entry point and no overrides (`naga/src/back/pipeline_constants.rs:98`). The first call in `stage_compiler.rs` keeps only the selected entry point and takes the overrides arena (`module.overrides.take()`), so the module that hal gets always meets that condition. The PR adds a public hal API field (a breaking change for hal users) for no measured or reasoned gain.
  2. [medium, from code] `tests/tests/wgpu-gpu/shader/shared_module_overrides.rs` The new test also passes on trunk, because hal output does not change. It does not show the skip.
  3. Override processing: no path skips it. Only `stage_compiler.rs:198` sets `true`, after it processed the overrides with the same entry point and passed empty constants to hal. The indirect-validation, timestamp-normalization, shader-module and example paths set `false`. In release builds, a hal caller who sets `true` with non-empty constants gets the constants ignored silently (only a `debug_assert`), but that is within the hal safety contract.
- **To land:** Not recommended. If the author has a profile that shows a clone, ask for it first.
- **Move-along action:** comment that `process_overrides` already borrows on the second call (pipeline_constants.rs:98) and ask inner-daemons to close the PR or show the clone in a profile.
- **Depth:** full

#### [#11076](https://github.com/gfx-rs/wgpu/issues/11076): [naga-types, wgpu-core-remote] Enable `allow_attributes` and `allow_attributes_without_reason` lints ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-22.
- **Waiting:** 8 days, since 2026-11-22 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A small lint change that follows the merged [#11066](https://github.com/gfx-rs/wgpu/issues/11066).
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-25, atorcam102, PR update (no comments).
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9716](https://github.com/gfx-rs/wgpu/issues/9716). Enables both lints in `naga-types` and `wgpu-core-remote`. Replaces `#[allow(missing_docs)]` on `ExternalTextureTransferFunction` with four field docs. Gives the crate-level `too_many_arguments` allow a reason. Turns the `rustdoc::private_intra_doc_links` allow on `Hub` into an `expect`. Removes the unused `Storage::iter`. The body omits the template's LLM-use section and the agent-disclosure lines.
- **Findings:**
  1. [low] Not only lint attributes: it adds field docs and removes dead `Storage::iter` (pub(crate), no callers). Both are trivial and the description states them.
  2. `#[expect]` coverage: the only new `expect` is `rustdoc::private_intra_doc_links` on `Hub`. rustdoc reports that lint with and without `--document-private-items`, and CI runs both doc builds for `wgpu-core-remote`. I found no expect that can fail in a configuration that CI does not build.
- **To land:** Approve and queue.
- **Move-along action:** approve.
- **Depth:** full

#### [#11077](https://github.com/gfx-rs/wgpu/issues/11077): Indirect trace rays ([@JMS55](https://github.com/JMS55))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-27.
- **Waiting:** 6 days, since 2026-11-24 (author replied after the last review contact). Last review contact: 2026-11-23, Vecvec, review changes_requested.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance normal; The code is close and the feature is gated, but a member must re-review and decide one design question, and the feature is experimental with a limited audience (the v31 milestone is the only reason it is not low).
- **Waiting on:** Vecvec (member). His "changes requested" review from 2026-11-23 is not dismissed. The author pushed the fix on 2026-11-24 and Vecvec and cwfitzgerald have open review requests.
- **Last activity:** 2026-11-30, GitHub update with no new comment or commit. Last commit: 2026-11-27, merge of trunk by JMS55. Last reply: 2026-11-24, JMS55 answered the three inline comments.
- **Approvals:** none. Review decision: CHANGES_REQUESTED (Vecvec, member). Milestone: v31.
- **CI:** green.
- **Summary:** Adds `RayTracingPass::trace_rays_indirect`, Vulkan only (`vkCmdTraceRaysIndirectKHR`), behind the new feature `EXPERIMENTAL_RAY_TRACING_PIPELINES_INDIRECT` (bit 44). With `InstanceFlags::VALIDATION_INDIRECT_CALL`, wgpu-core ends the hal ray tracing pass, runs a compute shader that copies the 3 counts to an internal buffer (or writes zeros if a count is above the per-dimension limits or `max_ray_dispatch_count`), then starts a new hal pass and restores pipeline, bind groups and immediates. The internal `Dispatch` validation object is split into a shared source layout plus one `ValidationPipeline` per call type. Adds 7 GPU tests.
- **Review request status (Vecvec, 2026-11-23, "changes requested"):**
  1. Blocking: "confused about the feature support". The first version made `rayTracingPipelineTraceRaysIndirect` a requirement for all of `EXPERIMENTAL_RAY_TRACING_PIPELINES` (Vecvec: this drops about 3.5 % of devices that support ray tracing pipelines on gpuinfo). Addressed in commit "Gate indirect trace rays behind its own feature" (2026-11-24): the new feature is reported only if `rayTracingPipelineTraceRaysIndirect` is set (`wgpu-hal/src/vulkan/adapter.rs:1134`), and the base feature no longer needs it. Checked in code. Vecvec did not re-review.
  2. Non-blocking: "Is it possible to use ray tracing pipelines for the indirect dispatch validation?" (instead of ending and restarting the pass). The author declined ("kinda messy"). Open: a maintainer must accept or reject this.
  3. Non-blocking: explain the odd indirect offsets in the test. Addressed: the test has a comment at `tests/tests/wgpu-gpu/ray_tracing/trace_rays_indirect.rs:93`.
- **Gate:** experimental. The feature is in `Features::all_experimental_mask()`, so a device needs `ExperimentalFeatures::enabled()` (unsafe). wgpu-core checks the feature, `INDIRECT` usage, 4-byte offset alignment, buffer overrun, same device and `DownlevelFlags::INDIRECT_EXECUTION`. Without `VALIDATION_INDIRECT_CALL`, counts above the limits are documented as undefined behavior; this is acceptable under the experimental opt-in.
- **Findings:**
  1. [medium] PR body: the box "This PR was automatically created by an Agent" is checked, and "LLM Use" says the code is AI-generated and the tests were "only skimmed". The box "I self-reviewed and fully understand this PR" is also checked. The repository does not allow fully agentic PRs. A maintainer must confirm that the author vouches for the test code too.
  2. [low] `wgpu-core/src/command/ray_tracing_pass.rs:1123` The validation path ends and restarts the hal pass inside the user's pass. The pass label moves to a debug marker around the hal passes to keep one label. This is correct (from code) but adds one compute pass per indirect call; it is the cost behind review item 2.
  3. [low] `wgpu-core/src/command/mod.rs:2098` The error text "In a trace rays command, indirect:true" copies the dispatch wording; it is acceptable but not good text.
  4. [low] Checked and correct (from code): the validation shader checks the product against `max_ray_dispatch_count` without `u32` overflow; `trace_rays_params(...).expect(...)` cannot fire because the feature is checked before it and `Dispatch::new` gets the device features; the indirect buffer gets `SHADER_DEVICE_ADDRESS` on Vulkan only when the feature is on; the Vulkan feature struct is now queried.
- **To land:** Vecvec re-reviews and clears the "changes requested" state; a maintainer decides on review item 2; the author confirms the disclosure. Rebase after [#11078](https://github.com/gfx-rs/wgpu/issues/11078) if that lands first (one-line conflict in `wgpu-core/src/command/mod.rs`).
- **Move-along action:** Ask Vecvec to re-review (the blocking item is fixed) and to say whether the compute-pass validation is acceptable.
- **Depth:** full (wgpu-core, wgpu-hal, wgpu-types, wgpu; test file read for structure and coverage, not line by line).

#### [#11078](https://github.com/gfx-rs/wgpu/issues/11078): Raytracing acceleration structure refits ([@JMS55](https://github.com/JMS55))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort high; importance normal; A large unreviewed diff (about 2100 lines, 1334 of them one test file) with a breaking API design, for an experimental feature that Bevy wants for skinned meshes.
- **Waiting on:** a maintainer. Vecvec has a review request. No maintainer replied since it opened on 2026-11-22.
- **Last activity:** 2026-11-29, JMS55 pushed 4 commits ("Address review feedback ...", flag check inline, trunk merge). No review feedback is visible on GitHub.
- **Approvals:** none. Review decision: REVIEW_REQUIRED.
- **CI:** green.
- **Summary:** Implements acceleration structure updates (refits). `AccelerationStructureUpdateMode`/`update_mode` is removed; each `BlasBuildEntry` and the new `TlasBuildEntry { tlas, mode }` carry `AccelerationStructureBuildMode::{Build, Update}` (breaking; ray tracing is experimental). wgpu-core checks `ALLOW_UPDATE` at encode, and at submit checks that the previous submitted build had the same inputs (BLAS: geometry count, vertex/index counts and stride per geometry, or AABB count and stride; TLAS: instance count). It restores this record if a submission fails. Building the same BLAS or TLAS twice in one call becomes a validation error. Updates run in place with `update_scratch_size`; Metal passes a nil destination for in-place refits.
- **Gate:** experimental. All entry points need `EXPERIMENTAL_RAY_QUERY` or `EXPERIMENTAL_RAY_TRACING_PIPELINES`, which need `ExperimentalFeatures::enabled()` (unsafe).
- **Findings:**
  1. [low] `wgpu-core/src/ray_tracing.rs` `BlasGeometrySignature` omits formats, geometry flags and transform use. Checked (from code): `iter_blas` already forces these to equal the creation descriptor or the `USE_TRANSFORM` flag, so the Vulkan rules for an update (same `maxVertex`, primitive count, formats, flags, transform presence) all hold. Index values and active/inactive primitives are not checked and are documented as undefined results, as Vulkan also leaves them.
  2. [low] `wgpu-core/src/command/ray_tracing.rs` `build_blas` The TLAS update adds `BUILD_OUTPUT -> BUILD_INPUT` to the barrier. BLAS updates depend on the end-of-call barrier of the earlier build call (`BUILD_OUTPUT` in its source). Correct by reading (from code); the author reports clean Vulkan sync validation.
  3. [low] Metal is not tested (no CI hardware). The Metal change is small (`wgpu-hal/src/metal/command.rs`, nil destination when source and destination are equal).
  4. [low] PR body: code, tests and most of the description are AI-generated; the box "description written by an Agent" is checked and "automatically created by an Agent" is not.
- **To land:** a maintainer review, with a decision on the explicit-mode API that replaces `PreferUpdate`. Rebase against [#11080](https://github.com/gfx-rs/wgpu/issues/11080) and [#11077](https://github.com/gfx-rs/wgpu/issues/11077), whichever lands first.
- **Move-along action:** Ask Vecvec (requested reviewer, ray tracing owner) to review the API shape first, before a line review of the 1334-line test.
- **Depth:** targeted. Full read of wgpu-core, wgpu-hal, wgpu-types and wgpu changes; `tests/tests/wgpu-gpu/ray_tracing/as_update.rs` (1334 lines) and the example updates were skimmed only.

#### [#11080](https://github.com/gfx-rs/wgpu/issues/11080): Add flags for tlas instances ([@Vecvec](https://github.com/Vecvec))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 7 days, since 2026-11-23 (no author action after the last review contact). Last review contact: 2026-11-23, JMS55, comment.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; A small, correct diff with only doc and error-text fixes, for an experimental feature.
- **Waiting on:** a member approval. JMS55 (collaborator) approved, but the review decision is REVIEW_REQUIRED, so a member approval is necessary. No review requests.
- **Last activity:** 2026-11-29, Vecvec merged trunk. 2026-11-23, JMS55 withdrew his test request ("I misread the test").
- **Approvals:** JMS55 (collaborator, 2026-11-22; does not satisfy branch protection).
- **CI:** green.
- **Summary:** Adds `AccelerationStructureInstanceFlags` (`FRONT_FACE_CCW`, `FORCE_OPAQUE`, `FORCE_NO_OPAQUE`) as a new public field on `TlasInstance` and a new argument of `TlasInstance::new`, and maps them on Vulkan, DX12 and Metal. wgpu-core rejects an instance with both opaque flags. Adds a doc section on winding and one test.
- **Gate:** experimental. TLAS builds need `EXPERIMENTAL_RAY_QUERY` or `EXPERIMENTAL_RAY_TRACING_PIPELINES` (unsafe opt-in). Unknown flag bits (through `from_bits_retain`) are dropped by the hal `contains` checks, so they do not reach the instance data (from code).
- **Findings:**
  1. [low] `wgpu/src/api/blas.rs:122` Adding an argument to `TlasInstance::new` and a public field to `TlasInstance` is a breaking change. The changelog line (`CHANGELOG.md:204`) is under new features and does not say this.
  2. [low] `wgpu-core/src/command/ray_tracing.rs:267` `TlasInstanceFlagsInvalid` carries only the flags. Other instance errors carry the TLAS ident and the instance index; this one should too.
  3. [low] The description says these are "the three flags that every backend supports". Disable-triangle-culling is a fourth (Vulkan `TRIANGLE_FACING_CULL_DISABLE`, DX12 `TRIANGLE_CULL_DISABLE`, Metal `DisableTriangleCulling`). Ask if the omission is intended.
  4. [low] Doc text: `wgpu/src/documentation/extensions/ray_tracing.rs:52` has no final period; `wgpu/src/api/blas.rs:78` says "both ... are both specified".
  5. [low] Checked and correct (from code): bit values and the `<< 24` position match `VkAccelerationStructureInstanceKHR` flags, `D3D12_RAYTRACING_INSTANCE_FLAGS` and `MTLAccelerationStructureInstanceOptions`. Vulkan `TRIANGLE_FLIP_FACING` is the same bit as `TRIANGLE_FRONT_COUNTERCLOCKWISE`.
  6. [low] Agent disclosure: "written by hand". The PR uses the older template without the agent boxes.
- **To land:** Agent fix: breaking-change note in the changelog, error ident and index, doc typos. A member approves. Rebase against [#11078](https://github.com/gfx-rs/wgpu/issues/11078) if that lands first (text conflict in `wgpu-core/src/ray_tracing.rs`, and the new test uses the old `build_acceleration_structures(..., [&tlas])` form).
- **Move-along action:** Approve after the small fixes, and decide the landing order with [#11078](https://github.com/gfx-rs/wgpu/issues/11078).
- **Depth:** full.

#### [#11101](https://github.com/gfx-rs/wgpu/issues/11101): fix(core): skip the redundant surface transition at present ([@wick3dr0se](https://github.com/wick3dr0se))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-26.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer (first review). atorcam102 (contributor, not a member) reviewed, found a bug, and confirmed the fix on 2026-11-26.
- **Last activity:** 2026-11-26, atorcam102, confirmed that ca23c2a fixes the `write_texture`-only case on DX12 and Vulkan.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** `Queue::present` calls `prepare_surface_texture_for_present` on every frame. For a texture that a submission used, that call allocates a submission and takes the pending-writes and tracker locks, then returns because the tracker already holds the texture in `PRESENT`. The PR calls it only when mip 0 is not initialized, or when `pending_writes` holds the texture (an unsubmitted `Queue::write_texture`). The author measures the present cost on RADV in mailbox mode at 56.4 us on 30.0.2 and 23.5 us with this PR (23.4 us on 29.0.4). Refs [#9937](https://github.com/gfx-rs/wgpu/issues/9937); the transition came from [#9361](https://github.com/gfx-rs/wgpu/issues/9361).
- **Findings:**
  1. [low] `wgpu-core/src/present.rs:399-410` from code: I checked the invariant. Each submission that uses a surface texture merges it to `PRESENT` (`queue.rs:2027` for pending writes, `queue.rs:2310` for command buffers), and texture init state is drained only at submit (`memory_init.rs:363`) or by `write_texture` into `pending_writes`. A discarded store marks the texture uninitialized again, so it takes the clear path. So for the rendered and pending-write cases no back end needs the skipped transition; Vulkan, DX12, Metal and GLES all see `PRESENT` already. One gap: a surface texture that the user wrote through `as_hal` and then marked with the unsafe `Texture::mark_externally_initialized()` is not in `PRESENT` and is now presented without the barrier. This is unsafe-API territory.
  2. [low] `wgpu-core/src/present.rs:410` from code: `prepare_surface_texture_for_present` calls `allocate_submission`, which fails on an invalid device. On trunk, presenting a rendered texture on a lost or destroyed device returns `SurfaceError::Device(Lost)` from that check. With the PR, the check is skipped and the hal present runs. The hal then reports its own error, so the effect is small, but it is not in the description.
  3. [low] No test. The `write_texture`-then-present case that the review found needs a regression test (a GPU test that writes a surface texture with `write_texture` and presents without `submit`). No changelog entry for the performance fix.
  4. [low] Process: no checklist. "LLM Use?" says an agent did the profiling and wrote the patch under the author's direction, the author vouches for it, and the description is the author's own.
- **To land:** add the regression test from finding 3 and a "Performance" changelog line; one member review.
- **Move-along action:** review the 19-line diff against finding 1 and ask the author for the test.
- **Release:** effort low; importance normal; A small diff with a correct invariant (checked in code), and it recovers a present-cost regression from v29 that shows only without vsync.
- **Depth:** full

#### [#11103](https://github.com/gfx-rs/wgpu/issues/11103): fix(core): Fix typo in blend factor error message ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-23.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A one-word fix to an error message.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-23, andyleiserson, opened.
- **Approvals:** none
- **CI:** green
- **Summary:** `ColorStateError::InvalidAlphaBlend` said "the shader output does have an alpha channel". The check at `wgpu-core/src/validation.rs:1240` fires when the output is not a 4-component vector, so the message now says "does not have". No test matches the old text. The body does not use the PR template and has no LLM-use section.
- **Findings:** none
- **To land:** Approve and queue.
- **Move-along action:** approve.
- **Depth:** full

#### [#11107](https://github.com/gfx-rs/wgpu/issues/11107): [wgpu-core] Enable `allow_attributes` and `allow_attributes_without_reason` lints ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-24.
- **Waiting:** 6 days, since 2026-11-24 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; About 250 changed lines, all lint attributes and reasons.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-25, atorcam102, PR update (no comments).
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9716](https://github.com/gfx-rs/wgpu/issues/9716). Enables both lints in `wgpu-core/Cargo.toml`. Changes `#[allow]` to `#[expect(..., reason)]`, adds reasons to bare `expect`s, splits the crate-level `#![allow(...)]` into one attribute per lint with the old comments as reasons, and removes allows that never fire (`reversed_empty_ranges`, `collapsible_match`, `large_enum_variant` on trace `Action`, `dead_code` on `PointerId` and `Snatchable::empty`). The body omits the template's LLM-use section and the agent-disclosure lines.
- **Findings:**
  1. The diff is only lint attributes, reasons and one comment. No code change.
  2. `#[expect]` coverage, from code: the `trivial_casts` expects in `Drop` impls fire in all builds, because `api_log!` expands to `log::trace!`/`log::info!`, which always type-checks its arguments. The `lock/mod.rs:52,65,72` and `rank.rs` `dead_code` expects follow `wgpu_validate_locks`, which is off on wasm and in release builds; CI builds both the off case (wasm clippy) and the on case (native debug with `observe_locks`). `command/bind.rs:280` puts `result_large_err` under `target_pointer_width = "64"`; CI runs clippy on 32-bit (ARMv7 Android, ppc32, wasm32) and 64-bit targets. The `diverging_sub_expression` expects without `wgsl` are covered by the no_std clippy job. Core MSRV 1.87 `cargo check --all-features` covers the rustc-lint expects. I found no new expect that can fail in a configuration that CI does not build.
  3. [low] `instance.rs:262` `cfg_attr(not(vulkan), expect(unused_variables, unused_mut))` on `create_surface_from_drm` applies only to the `drm` feature without Vulkan on Linux or BSD. CI never builds that. The expect exists on trunk; this PR adds only a reason.
  4. [low] Removing the `collapsible_match` allow is right for clippy 1.97 (CI). Developers on an older clippy see that warning again.
- **To land:** Approve and queue.
- **Move-along action:** approve.
- **Depth:** full

#### [#11120](https://github.com/gfx-rs/wgpu/issues/11120): feat(remote): prepare Firefox raytracing enablement by remoting experimental native ray queries and acceleration structures ([@mtavenrath](https://github.com/mtavenrath))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (author pushed after the last review contact). Last review contact: 2026-11-26, Vecvec, comment.
- **Verdict:** Needs a lot of work
- **Release:** effort high; importance normal; It exposes experimental ray queries to untrusted web content, which needs a security review, a Mozilla decision and a fix to wgpu-core validation first, and it only prepares a Firefox experiment.
- **Waiting on:** a maintainer. On 2026-11-30 the author answered Vecvec's request to split the PR (he removed the validation changes) and asked an inline question on test guidelines (`wgpu-core-remote/src/global/instance.rs`).
- **Last activity:** 2026-11-30, mtavenrath force-pushed two commits and replied to Vecvec.
- **Approvals:** none. Review decision: REVIEW_REQUIRED. No review requests.
- **CI:** green.
- **Summary:** Adds BLAS/TLAS creation, `BuildAccelerationStructures` and TLAS bindings to the wgpu-core-remote IPC types (triangles only, `Float32x3`, no transforms, no update, intersection index 0). Moves `EXPERIMENTAL_RAY_QUERY` into `FeaturesWebGPU` (bit 20) and `BLAS_INPUT`/`TLAS_INPUT` into `BufferUsagesWebGPU` (bits 10 and 11), removing `BufferUsagesWGPU`. Adds `InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY`: with it, strict-compliance filtering keeps ray query and the acceleration-structure limits, and the remote device code enables experimental features for a device that requests ray query.
- **Gate (untrusted content):** Content can request ray query only if the GPU process sets `ALLOW_EXPERIMENTAL_RAY_QUERY`; otherwise `map_device_descriptor` rejects it, and unknown feature bits are rejected (`wgpu-core-remote/src/global/instance.rs:141-146`, from code). Content can always put `BLAS_INPUT`/`TLAS_INPUT` in a buffer descriptor, but wgpu-core `create_buffer` rejects them without the feature (`require_acceleration_structures`). The BGL, BLAS, TLAS and build paths all check the feature in wgpu-core. So no non-standard feature is reachable without the policy flag. But see findings 1 and 2: the gate itself is not sound.
- **Findings:**
  1. [high] `wgpu-core/src/command/ray_tracing.rs:197` (from code) wgpu-core `build_acceleration_structures` and `iter_blas` (`:693`) do no `same_device` check on the BLAS, TLAS, vertex, index, transform or AABB buffers, or on the BLASes in TLAS instances (zero `same_device` calls in the file). Bind groups do check TLAS ownership. On trunk only experimental native code reaches this. This PR makes it reachable from untrusted content (`wgpu-core-remote/src/global/ray_tracing.rs:83` resolves IDs from any device and passes them on). A content process with two devices can make hal use resources of another device. The first version of the PR had "acceleration structure resource ownership" validation; the author removed it on 2026-11-30 when splitting. That validation must land in wgpu-core before this PR.
  2. [high] `wgpu-core-remote/src/global/instance.rs:170` (from code) `unsafe { ExperimentalFeatures::enabled() }` runs when untrusted content requests ray query. The only guard is `InstanceFlags::ALLOW_EXPERIMENTAL_RAY_QUERY` (`wgpu-types/src/instance.rs:256`), which safe code can set. The `ExperimentalFeatures::enabled` contract says the caller accepts "UB-containing bugs". So the safe wgpu-core-remote API reaches experimental UB risk without an unsafe opt-in, and web content triggers it. The opt-in must be an unsafe API for the embedder (for example an unsafe constructor or setter), and its docs must say that web content can then reach experimental code.
  3. [medium] `wgpu-types/src/buffer.rs:104` and `wgpu-types/src/features.rs` Non-standard bits move into the WebGPU masks that untrusted content can express. wgpu-core gates them (see Gate), so this is not a hole. But it breaks the design that remote types cannot express non-standard features, and bits 10 and 11 and feature bit 20 may clash with future spec values. Also, `deno_webgpu/device.rs` now accepts these bits through `from_bits_retain`. A maintainer must decide this.
  4. [medium] PR body: the description still says "Validate acceleration structure resource ownership and reject non-finite TLAS transforms" and lists a `tlas_non_finite_transform` test. The current commits do not contain these. Non-finite instance transforms now reach hal unchecked; the PR does not say if this is safe on all backends.
  5. [medium] Semantic conflicts (merge-tree is clean, the build would fail): `wgpu-core-remote/src/global/ray_tracing.rs:42,66` set `update_mode`, which [#11078](https://github.com/gfx-rs/wgpu/issues/11078) removes, and the remote code builds `BlasBuildEntry`/`TlasPackage` without the `mode` field that [#11078](https://github.com/gfx-rs/wgpu/issues/11078) adds. `:134` builds `ArcTlasInstance` without the `flags` field that [#11080](https://github.com/gfx-rs/wgpu/issues/11080) adds.
  6. [low] `CHANGELOG.md` The new entries have no "By @... in [#11120](https://github.com/gfx-rs/wgpu/issues/11120)" attribution. The breaking change to `BufferUsagesBits` (`[u32; 2]` to `[u32; 1]`) and to `from_internal_flags` is in "Major changes", which is correct.
  7. [low] Agent disclosure: Codex wrote code, tests and the description; the box "automatically created by an Agent" is not checked; the author says he reviewed interactively.
- **To land:** Land wgpu-core ownership validation for acceleration structure builds first. Make the experimental opt-in unsafe for the embedder. Get a Mozilla security sign-off (Vecvec also suggested this). Decide on the non-standard bits in the WebGPU masks. Update the description. Rebase after [#11078](https://github.com/gfx-rs/wgpu/issues/11078) and [#11080](https://github.com/gfx-rs/wgpu/issues/11080). Answer the author's question on test guidelines.
- **Move-along action:** Reply that the ownership validation (the part removed on 2026-11-30) is a precondition, not a separate topic, and ask for an unsafe opt-in instead of a safe instance flag; loop in a Firefox WebGPU maintainer.
- **Depth:** full.

#### [#11123](https://github.com/gfx-rs/wgpu/issues/11123): fix(core): Validate all cmdbufs before deferred query set resolution ([@andyleiserson](https://github.com/andyleiserson))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-26.
- **Waiting:** 4 days, since 2026-11-26 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance high; Untrusted content can make wgpu-core copy never-written query slots, which on Vulkan can hang the GPU or lose the device, and the fix is a small code move.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-26, andyleiserson, opened.
- **Approvals:** none
- **CI:** green
- **Summary:** `Queue::submit` validated each command buffer and ran `process_deferred_query_set_resolves` in the same first loop. That function changes global state: it ORs the command buffer's query writes into `QuerySet::initialized_slots`. The PR moves the call to the second loop, which runs only after all command buffers pass validation and loses the device on error. It adds a `QUERY_SET_INITIALIZED_SLOTS` rank under `DEVICE_TRACKERS`, because the call now runs with the trackers locked. Two GPU tests (occlusion, timestamp) submit a valid buffer with an invalid one and check that a later resolve gives zeros. LLM use: tests only.
- **Findings:**
  1. What goes wrong without the fix, from code: in `submit([A, B])`, A is valid and B fails validation (for example, B uses a destroyed buffer). A's slots are marked initialized, but A never runs. The submit returns a validation error without device loss. A later `resolve_query_set` treats those slots as written and records `copy_query_results` instead of a clear. On Vulkan the copy uses `QueryResultFlags::WAIT` (`wgpu-hal/src/vulkan/command.rs:623`) on queries that were never reset or written; the Vulkan spec allows device loss in that case. On other backends the resolve returns stale or undefined values. This is not a panic: `try_raw().unwrap()` in the function runs only on validated resources. A web page can reach this through `GPUQueue.submit` with a destroyed buffer, so the impact is a GPU hang or device loss caused by untrusted content, and a hole in the query-initialization guarantee. The bug is in v30 (query set initialization tracking came in ab33a724d), so it is not a regression.
  2. [low] Order is the same as before: each command buffer's resolves run before its "Transit" pass is pushed to the front, and the slot updates happen in submit order. Later command buffers in the same submit see earlier ones' writes, as before.
  3. [low] No CHANGELOG entry. Optional under the repository rule (wgpu-core fix), but the behavior is visible to `wgpu` users.
- **To land:** Approve and queue. Optional: a CHANGELOG line under bug fixes.
- **Move-along action:** approve.
- **Depth:** full

#### [#11129](https://github.com/gfx-rs/wgpu/issues/11129): core: lazily initialize default external texture parameters ([@simzy39](https://github.com/simzy39))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort medium; importance low; It is a memory optimization with new concurrency and lock-order reasoning in device code that needs a careful review, and nothing breaks without it.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-29, simzy39, force-push (changelog line).
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9818](https://github.com/gfx-rs/wgpu/issues/9818), independent of [#11130](https://github.com/gfx-rs/wgpu/issues/11130). The device creates the default external-texture params buffer and its staging upload on the first bind group that binds a `TextureView` to an `ExternalTexture` slot, through a `OnceCell`, instead of at device creation. The description reports 4 MiB less allocator reservation at idle with the `memory_usage` hint, and 16 to 64 MiB with the `performance` hint, on Intel Arc. LLM use: Codex and Claude Code for code, tests and benchmarks, Grok for edits. The "description was written by an Agent" box is checked; the "I self-reviewed and fully understand this PR" box is not checked.
- **Findings:**
  1. [medium] Repository policy: the author did not check "I self-reviewed and fully understand this PR", and an agent wrote the description. Ask the author to confirm that they understand and vouch for each change before a review.
  2. [low] `wgpu-core/src/device/resource.rs:3809` `create_external_texture_binding_from_view` now `expect`s that the buffer exists. The pre-scan at `resource.rs:3908` uses the same condition as the only call site (`Br::TextureView` with a layout entry of type `ExternalTexture`), so I found no path to the panic. The invariant is not enforced by types; a future call site must call the init first.
  3. [low] `resource.rs:726` If the queue is gone, the buffer is created but not written. No submit can read it then, so this is safe, but it binds an uninitialized buffer into the bind group.
  4. [low] The pre-scan runs on every `create_bind_group`. The description reports p50 ratios of 0.93 to 0.96 against trunk and says it does not treat the call as unchanged.
  5. [low] The CHANGELOG entry is long for the file's style.
- **To land:** Author confirms the self-review box; a maintainer reviews the `OnceCell` and queue-drop reasoning; shorten the CHANGELOG line.
- **Move-along action:** ask simzy39 to check the self-review box or say which parts they do not vouch for.
- **Depth:** full (memory figures not checked)

#### [#11134](https://github.com/gfx-rs/wgpu/issues/11134): [deno] Don't panic on a lost device, and resolve device.lost after destroy() ([@matthargett](https://github.com/matthargett))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 2 days, since 2026-11-28 (no author action after the last review contact). Last review contact: 2026-11-28, sagudev, review commented.
- **Verdict:** Needs a bit of work
- **Waiting on:** author. sagudev (collaborator) said on 2026-11-28 that pending callbacks must always be called and that `deno_webgpu` should ignore poll errors. That is possible only after [#11169](https://github.com/gfx-rs/wgpu/issues/11169) lands.
- **Last activity:** 2026-11-29, matthargett, merged trunk.
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** Two commits in `deno_webgpu`. (1) `mapAsync()` rejects with an `AbortError` when `poll` fails, `onSubmittedWorkDone()` resolves, the callbacks' channel sends no longer `unwrap()`, the device-lost task no longer `unwrap()`s a resolver that the finalizer may have removed, and the per-device tables use a counter instead of the device address. (2) `GPUDevice.destroy()` polls with `wait_indefinitely()` instead of one non-blocking poll, so `device.lost` resolves when work was in flight. Without (2), `cts_runner` exits with status 0 and no results for `uncapturederror:iff_uncaptured` (in `cts_runner/test.lst`) on Metal, so `cargo xtask cts` counts missing results as a pass. Changelog added.
- **Findings:**
  1. [medium] `deno_webgpu/buffer.rs:281`, `deno_webgpu/queue.rs:98` from code: the poll-error handling works around a wgpu-core bug. On trunk, a fence error in `Device::maintain` returns early and never completes pending maps or work-done callbacks, so deno must stop on the error. [#11169](https://github.com/gfx-rs/wgpu/issues/11169) fixes this in wgpu-core: `poll` then returns `Ok` and the map callback gets `DeviceError::Lost`. After [#11169](https://github.com/gfx-rs/wgpu/issues/11169), these two hunks are not necessary, and sagudev's request (ignore poll errors and keep polling) becomes safe. Without [#11169](https://github.com/gfx-rs/wgpu/issues/11169), ignoring the errors hangs `mapAsync()` forever, as the author measured on the Mali-G52.
  2. [low] `deno_webgpu/device.rs:158` from code: `destroy()` now blocks the JS thread until the GPU finishes all submitted work. The spec does not make `destroy()` wait. A long or hung submission stalls the event loop. A non-blocking loop of polls in a task that resolves `device.lost` avoids this, at more cost in code.
  3. [low] `deno_webgpu/buffer.rs:228`, `:281` from code, a condition that exists on trunk: when `mapAsync()` rejects, the deno-side `map_state` stays `Pending`, so `mapState` reports "pending" after the rejection.
  4. [low] No automated test; evidence is CTS runs on Metal, a Mali-G52 and an Adreno 540.
  5. [low] Process: "This PR was automatically created by an Agent" is checked. "The description was automatically written by an Agent" is not checked, but "LLM Use?" says Claude Code "wrote the code, ran the tests and drafted this description". The two disagree. A maintainer must decide if this PR is within the policy on agentic PRs.
- **To land:** land [#11169](https://github.com/gfx-rs/wgpu/issues/11169) first; then the author changes the poll-error handling to what sagudev asked for, or keeps it as a defensive path with sagudev's agreement; fix the disclosure box. Commit (2) can land on its own.
- **Move-along action:** tell the author that [#11169](https://github.com/gfx-rs/wgpu/issues/11169) completes the callbacks in wgpu-core, and ask him to rebase on it and follow sagudev's comment.
- **Release:** effort medium; importance normal; It depends on [#11169](https://github.com/gfx-rs/wgpu/issues/11169) and a reviewer request, and it fixes deno panics plus CTS cases that silently report no result in CI.
- **Depth:** full

#### [#11141](https://github.com/gfx-rs/wgpu/issues/11141): [naga] Enable `allow_attributes` and `allow_attributes_without_reason` lints in the backends ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-28.
- **Waiting:** 2 days, since 2026-11-28 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; A mechanical lint change to `naga/src/back`.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-28, atorcam102, two follow-up commits that keep three toolchain-dependent allows.
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9716](https://github.com/gfx-rs/wgpu/issues/9716). Enables both lints for `naga/src/back` with a module-level `#![warn]` in `back/mod.rs`. Turns 18 `too_many_arguments` allows into expects with reasons. Puts `ContinueCtx::clear`'s `dead_code` expect under `cfg_attr(not(hlsl_out))`. Removes two allows that never fire. Keeps `allow` (with `clippy::allow_attributes` allowed next to it) where the lint depends on the target, feature set or toolchain: the `FloatCore` import, `dead_code` on `Baked`, `clippy::panic` in `external_texture_argument_key`, and `large_stack_frames` on GLSL `write_expr`. The body omits the template's LLM-use section and the agent-disclosure lines.
- **Findings:**
  1. The diff is only lint attributes and reasons.
  2. `#[expect]` coverage, from code: `continue_forward` compiles only with `hlsl_out` or `glsl_out`, and `clear` has its only caller in the HLSL writer. The cfg uses the `hlsl_out` alias, so `hlsl-out-if-target-windows` is also correct. CI builds `glsl-out` alone and `hlsl-out` alone. The cargo-generate `custom-backend` job (`cargo +1.87 check`, `-D warnings`) is the reason for the kept allows. I found no expect that can fail in a configuration that CI does not build.
  3. [low] Interaction with [#11166](https://github.com/gfx-rs/wgpu/issues/11166): see that entry.
- **To land:** Approve and queue, together with [#11166](https://github.com/gfx-rs/wgpu/issues/11166) or before it.
- **Move-along action:** approve.
- **Depth:** full

#### [#11166](https://github.com/gfx-rs/wgpu/issues/11166): [naga] Enable `allow_attributes` and `allow_attributes_without_reason` lints outside the backends ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; One cfg needs the `msl_out` alias, which is a one-line agent fix.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-29, atorcam102, opened.
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9716](https://github.com/gfx-rs/wgpu/issues/9716). Enables both lints crate-wide in naga and in `naga/tests/naga/main.rs`, with a temporary `#[allow]` on `pub mod back` until [#11141](https://github.com/gfx-rs/wgpu/issues/11141) lands. Turns allows that always fire into expects with reasons, removes allows that never fire (including five `private_intra_doc_links` in `ir/mod.rs`), and keeps `allow` where the lint fires only for some targets, feature sets, macro arms or toolchains. The body omits the template's LLM-use section and the agent-disclosure lines.
- **Findings:**
  1. [medium, from code] `naga/src/proc/index.rs:343` The `BoundsCheck` expect uses `not(feature = "msl-out")`, but the MSL backend compiles under the `msl_out` alias, which `msl-out-if-target-apple` also turns on (`naga/build.rs`). A build on Apple with `msl-out-if-target-apple` and without `msl-out` reads the fields in `back/msl/writer.rs:3491`, so `dead_code` does not fire and the expect is unfulfilled. CI never builds that feature (wgpu-hal uses `naga/msl-out`). The result is a warning, so it breaks only `-D warnings` builds where naga is a path dependency. Fix: use `not(msl_out)`.
  2. [low] Not only lint attributes: `naga/tests/naga/snapshots.rs` drops the unused `info` binding. The behavior is the same; the `unwrap_or_else` still panics on a validation error.
  3. [low] With [#11141](https://github.com/gfx-rs/wgpu/issues/11141): after both land, the `#[allow]` on `pub mod back` (`naga/src/lib.rs:116-121`) and the `#![warn]` in `back/mod.rs:4` are redundant. Either landing order compiles, because the inner `#![warn]` in `back/mod.rs` comes after the outer `#[allow]` on the same module. A follow-up should remove both.
  4. [low] `proc/constant_evaluator.rs` keeps `#[expect(clippy::missing_const_for_fn, reason = "MSRV")]`; the reason does not say what MSRV prevents.
- **To land:** Agent fix: change `not(feature = "msl-out")` to `not(msl_out)` at `proc/index.rs:343`. Remove the `pub mod back` allow after [#11141](https://github.com/gfx-rs/wgpu/issues/11141) lands.
- **Move-along action:** ask atorcam102 to use the `msl_out` alias.
- **Depth:** full

#### [#11169](https://github.com/gfx-rs/wgpu/issues/11169): Complete outstanding work when the hal reports device loss during poll ([@lexoliu](https://github.com/lexoliu))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; has conflicts; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Waiting on:** maintainer (first review; andyleiserson asked for this split on [#10875](https://github.com/gfx-rs/wgpu/issues/10875)). The author must also rebase.
- **Last activity:** 2026-11-29, lexoliu, opened the PR as a split of [#10875](https://github.com/gfx-rs/wgpu/issues/10875).
- **Approvals:** none. GitHub says `REVIEW_REQUIRED`.
- **CI:** green
- **Summary:** When the hal `wait` or `get_fence_value` fails in `Device::maintain`, trunk loses the device and returns `Err(WaitIdleError::Device)`. `wgpu::Device::poll` sends that to `handle_error_fatal` (`wgpu/src/backend/wgpu_core.rs:1716`), so each device loss seen by `poll` panics the app, on all back ends. Later polls also return early, so pending `map_async`, `on_submitted_work_done` and BLAS compaction callbacks never run. The PR adds `complete_work_of_lost_device`: it fires all work-done closures, fails all pending maps (idle and in flight) and BLAS read-backs with `DeviceError::Lost`, and returns `Ok(WaitSucceeded)` or `Ok(Poll)`. In-flight submissions stay tracked until `Queue::drop`, and `release_gpu_resources` is not called. `Device::lose` returns early if the device is already invalid, so a pending `Destroyed` reason from `Device::destroy` is kept. Two unit tests with a noop device whose fence reports loss. Changelog added. Part of [#10031](https://github.com/gfx-rs/wgpu/issues/10031); related to [#9579](https://github.com/gfx-rs/wgpu/issues/9579) and [#9278](https://github.com/gfx-rs/wgpu/issues/9278).
- **Findings:**
  1. [medium] Conflict with trunk in `wgpu-core/src/device/resource.rs`: [#11172](https://github.com/gfx-rs/wgpu/issues/11172) changed `Device::lose` to `let was_valid = self.valid.swap(...)` plus a log of the driver. The PR's early return (`resource.rs:5731`) must keep that log on the first loss. A small rebase.
  2. [medium] `wgpu-core/src/device/resource.rs:1253` from code: after a loss, in-flight `ActiveSubmission`s stay until `Queue::drop`, so `poll` never returns `QueueEmpty` and `Queue::is_empty`-style checks stay false. A user loop that polls until the queue is empty spins forever on a lost device, where trunk panicked. The PR documents this nowhere (the old [#10875](https://github.com/gfx-rs/wgpu/issues/10875) had a doc comment). Ask for a doc line on `PollStatus`/`Device::poll` or in the changelog.
  3. [low] `wgpu-core/src/device/resource.rs:5731` from code: the early return in `lose` changes all callers, not only `poll`. After `Device::destroy`, a later hal error (for example from a submit) no longer reports `DeviceLostReason::Unknown`; the device reports `Destroyed` when the queue empties or the fence fails. This matches the spec for `destroy()`, and the second test covers it.
  4. [low] `wgpu-core/src/resource.rs` from code: `Blas::read_back_compact_size` now checks device validity before it reads the compaction buffer, so it does not read a buffer that the GPU may not have written. Correct and needed for the drain.
  5. [low] `wgpu-core/src/device/resource.rs:5857` the test wraps every `DynDevice` method by hand (about 400 lines). Each new `DynDevice` method must be added here too.
  6. [low] Process: no "LLM Use?" section and no agent-disclosure lines. The parent [#10875](https://github.com/gfx-rs/wgpu/issues/10875) says Claude Opus implemented the code under the author's direction.
- **To land:** rebase on [#11172](https://github.com/gfx-rs/wgpu/issues/11172); add a doc line for finding 2; review by andyleiserson or inner-daemons.
- **Move-along action:** ask the author to rebase, then ask andyleiserson to review, since he asked for the split.
- **Release:** effort medium; importance high; A wgpu-core lifecycle change that needs a careful review, and it removes a panic that every device loss seen by `poll` causes on all back ends.
- **Depth:** full (the test harness was read for what it fakes, not line by line)

#### [#11170](https://github.com/gfx-rs/wgpu/issues/11170): Ray query tests ([@Vecvec](https://github.com/Vecvec))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-29.
- **Waiting:** 1 day, since 2026-11-29 (ready, no review contact). Last review contact: none.
- **Verdict:** Needs a bit of work
- **Release:** effort low; importance low; A 192-line test-only PR with one small limits fix to make.
- **Waiting on:** author (finding 1), then a maintainer review. No reviewer is requested.
- **Last activity:** 2026-11-29, Vecvec, opened with four commits.
- **Approvals:** none. reviewDecision: `REVIEW_REQUIRED`.
- **CI:** green (65 success, 2 neutral, 2 skipped). `ray_tracing::ray_query::basic` runs and passes on Vulkan llvmpipe (Linux job log).
- **Summary:** Adds `ray_query_test`, a helper in a new `tests/tests/wgpu-gpu/ray_tracing/ray_query.rs` that builds a one-triangle BLAS and TLAS, runs a WGSL compute shader, and expects `1` in an output buffer. Adds one test, `BASIC`: a ray along +z hits the triangle at z = 1 with `t` near 1.0, and a ray along -z misses. Adds `Z_TRIANGLE` to `ray_tracing/mod.rs` and uses the existing `AsBuildContext::with_vertices`. Marks Metal as an expected flaky failure because of [#9215](https://github.com/gfx-rs/wgpu/issues/9215); the author did not run it on Metal. No agent use.
- **Findings:**
  1. [medium] `tests/tests/wgpu-gpu/ray_tracing/ray_query.rs` `BASIC` requests `using_minimum_supported_ray_tracing_pipeline_values()` (`max_ray_dispatch_count` 2^30, `max_ray_recursion_depth` 1). The test uses only ray queries. Metal and DX12 report `max_ray_dispatch_count: 0` (`wgpu-hal/src/metal/adapter.rs:1709`, `wgpu-hal/src/dx12/adapter.rs:1109`), so the harness skips the test there as "Unsupported: Limits" (`tests/src/params.rs:154`). The test runs only on Vulkan with ray tracing pipelines. The Metal flaky marker and `disable_mtl_shader_validation()` have no effect. Remove the ray tracing pipeline limits. From code.
  2. [low] The flaky marker cites [#9215](https://github.com/gfx-rs/wgpu/issues/9215). The test builds the BLAS and TLAS in one `build_acceleration_structures` call, which [#10292](https://github.com/gfx-rs/wgpu/issues/10292) orders on Metal. After finding 1 is fixed and [#10292](https://github.com/gfx-rs/wgpu/issues/10292) lands, the marker can probably go.
  3. [low] The shader and the geometry are correct: the origin projects inside `Z_TRIANGLE` (x = 0, y between -0.5 and 0.5), the geometry is not opaque so `rayQueryConfirmIntersection` commits the candidate, and `kind == 1` is the triangle intersection.
  4. [low] `tests/tests/wgpu-gpu/ray_tracing/mod.rs`: [#10287](https://github.com/gfx-rs/wgpu/issues/10287) adds `mod transform;` on lines next to this PR's additions; a small rebase conflict is possible for the PR that lands second.
- **To land:** remove the ray tracing pipeline limits; member review; squash (the author asks for squash).
- **Move-along action:** ask Vecvec to drop `using_minimum_supported_ray_tracing_pipeline_values()` so that the test runs on Metal and DX12.
- **Depth:** full (192 lines).

#### [#11182](https://github.com/gfx-rs/wgpu/issues/11182): [tests, deno_webgpu, benches, naga-test, xtask] Enable `allow_attributes` and `allow_attributes_without_reason` lints ([@atorcam102](https://github.com/atorcam102))
- **Reviewed:** 2026-11-30
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Land as is
- **Release:** effort low; importance low; Lint attributes in non-published test and tool crates.
- **Waiting on:** maintainer (review).
- **Last activity:** 2026-11-30, atorcam102, opened.
- **Approvals:** none
- **CI:** green
- **Summary:** Part of [#9716](https://github.com/gfx-rs/wgpu/issues/9716). Enables both lints in `tests`, `deno_webgpu`, `benches`, `xtask` and `naga-test`. Turns always-firing allows into expects, puts wasm- or feature-dependent ones under `cfg_attr`, removes allows that never fire, and inlines a constant into three `xtask` format strings instead of expecting `uninlined_format_args`. The body omits the template's LLM-use section and the agent-disclosure lines.
- **Findings:**
  1. [low] Not only lint attributes: `xtask/src/changelog.rs` inlines `CHANGELOG_PATH_RELATIVE` into the format strings. The output is the same.
  2. `#[expect]` coverage, from code: the wasm-only expects in `tests/src/image.rs`, `init.rs`, `report.rs`, `expectations.rs` and `passthrough/mod.rs` match the cfgs of their users, and CI builds `wgpu-test` for native and for wasm32 (WebGPU and WebGL). The Emscripten and Miri branches of these cfgs are not built by the CI clippy jobs, but on those targets the expects are either inactive or match the `cfg(miri)` gates in `image.rs`. `#[expect(clippy::print_stdout)]` in `deno_webgpu/lib.rs` fires although the lint is allow-by-default, because `expect` sets the level. I found no expect that can fail in a configuration that CI does not build.
- **To land:** Approve and queue.
- **Move-along action:** approve.
- **Depth:** full

## CI, dependencies and your own PRs

#### [#10959](https://github.com/gfx-rs/wgpu/issues/10959): Fix indirect draw validation panic on noop ([@cwfitzgerald](https://github.com/cwfitzgerald))
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-16.
- **Waiting:** 14 days, since 2026-11-16 (no author action after the last review contact). Last review contact: 2026-11-16, andyleiserson, review approved.
- **Verdict:** Status note
- **Release:** effort low; importance normal; An approved fix for a panic in indirect draw validation on adapters with an offset alignment below 4; it needs only the queue command.
- **Waiting on:** author (queue it). andyleiserson approved on 2026-11-16.
- **Last activity:** 2026-11-18, cwfitzgerald, assigned andyleiserson. The approval is from 2026-11-16.
- **Approvals:** andyleiserson (review decision APPROVED)
- **CI:** green (66 pass, 1 skipped).
- **Summary:** Indirect draw validation reads the source buffer as `u32`, so it needs a lower bound of 4 on the dynamic offset alignment. Adapters that report a lower alignment (the noop backend reports 1) hit an assert panic. The fix adds the bound, removes the redundant assert, and borrows the limits instead of a clone per draw. Changes `wgpu-core/src/indirect_validation/{draw,mod}.rs`, adds a noop test in `tests/tests/wgpu-validation/noop.rs`, and a changelog entry.
- **Findings:** none (status only). andyleiserson asked in his approval why the test is in `noop.rs` and not with the other indirect draw tests (the existing ones have an `expect_noop` flag); he says it does not matter much. No reply. Disclosure: both agent boxes are checked; the LLM section says Opus found the bug, wrote the fix and tests, and drafted the description. The self-review box is checked.
- **To land:** optionally answer the test-location question; send to the merge queue. It can land before the release.
- **Move-along action:** Answer andyleiserson's question in one line and queue it.
- **Depth:** status only

#### [#11084](https://github.com/gfx-rs/wgpu/issues/11084): Update taiki-e/install-action action to v2.90.11 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort low; importance low; A patch update of a CI action.
- **Waiting on:** a maintainer, to merge.
- **Last activity:** 2026-11-30, renovate, rebase (1 commit).
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Patch update from v2.90.6 to v2.90.11 in 3 workflow files. It is not a major version. No code change is needed.
- **To land:** merge.
- **Move-along action:** merge.
- **Depth:** status only.

#### [#11085](https://github.com/gfx-rs/wgpu/issues/11085): Update tombi-toml/setup-tombi action to v1.11.3 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort low; importance low; A patch update of a CI action.
- **Waiting on:** a maintainer, to merge.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Patch update from v1.11.2 to v1.11.3 in `ci.yml`. It is not a major version. No code change is needed.
- **To land:** merge.
- **Move-along action:** merge.
- **Depth:** status only.

#### [#11087](https://github.com/gfx-rs/wgpu/issues/11087): Update Cargo.lock ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-23.
- **Waiting:** 7 days, since 2026-11-23 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort low; importance low; A lockfile refresh.
- **Waiting on:** a maintainer, to merge.
- **Last activity:** 2026-11-30, renovate, update.
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Lock file maintenance. The change is only in `Cargo.lock` (132 lines). Most crates move by a patch or minor version. The transitive crates `jiff`, `jiff-core` and `jiff-static` move to 1.0.x, a major version. They are not direct dependencies, so no code change is needed, and CI passes.
- **To land:** merge.
- **Move-along action:** merge.
- **Depth:** status only.

#### [#11174](https://github.com/gfx-rs/wgpu/issues/11174): Update cts digest to 5264afa ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort low; importance low; It moves the CTS revision by one digest.
- **Waiting on:** a maintainer, to merge.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** green on 65 checks. CI does not run the full CTS for this change, so new CTS failures can appear in the CTS run.
- **Summary:** Changes `cts_runner/revision.txt` from da7f102 to 5264afa. It is a digest update and not a major version. No code change is needed, but the CTS expectation lists (`fail.lst`) may need changes after the merge.
- **To land:** merge, and watch the next CTS run.
- **Move-along action:** merge.
- **Depth:** status only.

#### [#11175](https://github.com/gfx-rs/wgpu/issues/11175): Update EmbarkStudios/cargo-deny-action action to v2.1.5 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI green; last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort low; importance low; A patch update of a CI action.
- **Waiting on:** a maintainer, to merge.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Patch update from v2.1.4 to v2.1.5 (cargo-deny 0.22.2) in `ci.yml`. It is not a major version. No code change is needed.
- **To land:** merge.
- **Move-along action:** merge.
- **Depth:** status only.

#### [#11176](https://github.com/gfx-rs/wgpu/issues/11176): Update Rust crate libloading to 0.9 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI red (18 failed); last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort medium; importance low; A dependency update with breaking API changes, and nothing needs it.
- **Waiting on:** a person must write the code change, or close the PR.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** red. Windows jobs (Clippy, tests, API jobs, MSRV), the MSRV checks on Linux and Mac, cargo-deny and some examples fail. The log of Clippy Windows shows compile errors in wgpu-hal: `P: libloading::AsFilename` is not satisfied, and the variants `libloading::Error::CreateCString` and `CreateCStringWithTrailing` do not exist. The update causes this.
- **Summary:** Changes `libloading` from 0.8 to 0.9 in the workspace. It is a minor version by the label, but it is a breaking change for a 0.x crate. wgpu-hal needs code changes for the new `AsFilename` bound and the new error variants.
- **To land:** change the wgpu-hal code, check the MSRV and rebase. Or close the PR and add an ignore rule.
- **Move-along action:** do not merge. Decide if you want to spend time on this update.
- **Depth:** status only.

#### [#11177](https://github.com/gfx-rs/wgpu/issues/11177): Update Rust crate windows-core to 0.100 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI red (10 failed); last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort high; importance low; The Windows crates must move together, and the code needs changes.
- **Waiting on:** a person must make a grouped update of all `windows*` crates, or close the PR.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** red. Windows jobs, the Windows MSRV checks and cargo-deny fail. The log of Clippy Windows shows that `IDXGISwapChain1` does not implement `windows_core::Interface`, because the `windows` crate stays at 0.62 while `windows-core` moves to 0.100. cargo-deny reports duplicate entries for `windows-link`. The update causes this.
- **Summary:** Changes `windows-core` from 0.62 to 0.100 in the workspace. It is a breaking change (a minor version with a large jump in 0.x). It needs a matching update of `windows`, `windows-result` and the other `windows-*` crates, and probably code changes in wgpu-hal DX12.
- **To land:** a grouped update of all Windows crates (with [#11178](https://github.com/gfx-rs/wgpu/issues/11178)), with code changes.
- **Move-along action:** do not merge. Ask for a grouped Renovate rule, or close [#11177](https://github.com/gfx-rs/wgpu/issues/11177) and [#11178](https://github.com/gfx-rs/wgpu/issues/11178) and update the Windows crates by hand.
- **Depth:** status only.

#### [#11178](https://github.com/gfx-rs/wgpu/issues/11178): Update Rust crate windows-result to 0.100 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI red (5 failed); last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort high; importance low; It is part of the same Windows crate update as [#11177](https://github.com/gfx-rs/wgpu/issues/11177).
- **Waiting on:** a person must make a grouped update of all `windows*` crates, or close the PR.
- **Last activity:** 2026-11-30, renovate, rebase.
- **Approvals:** none.
- **CI:** red. Clippy Windows (x86_64 and aarch64), the Windows MSRV checks and cargo-deny fail. The log of Clippy Windows shows `windows_result::error::Error: core::error::Error` is not satisfied in wgpu-hal. cargo-deny reports duplicate entries for `windows-link` (0.2.1 and 0.100.0). The update causes this.
- **Summary:** Changes `windows-result` from 0.4 to 0.100 in the workspace. It is a breaking change. It needs a matching update of the other `windows-*` crates and code changes where wgpu-hal uses the error type as a `std::error::Error`.
- **To land:** a grouped update with [#11177](https://github.com/gfx-rs/wgpu/issues/11177), with code changes.
- **Move-along action:** do not merge. Same decision as [#11177](https://github.com/gfx-rs/wgpu/issues/11177).
- **Depth:** status only.

#### [#11179](https://github.com/gfx-rs/wgpu/issues/11179): Update Rust crate bincode to v3 ([@app](https://github.com/app)/renovate)
- **State (2026-11-30):** ready; mergeable; CI red (56 failed); last update 2026-11-30.
- **Waiting:** 0 days, since 2026-11-30 (ready, no review contact). Last review contact: none.
- **Verdict:** Status note
- **Release:** effort medium; importance low; A major update of a benchmark dependency that does not build.
- **Waiting on:** a person must change the benchmark code, or close the PR. Renovate also posted "Artifact update problem" and says not to merge it as it is.
- **Last activity:** 2026-11-30, renovate, comment: failed to update an artifact (`Cargo.lock`).
- **Approvals:** none.
- **CI:** red. Almost every job fails. The log shows `failed to select a version for bincode`: the package `wgpu-benchmark` uses the feature `serde` of `bincode`, and `bincode` 3.0.0 does not have this feature. The update causes this.
- **Summary:** Changes `bincode` from 2 to 3 in `Cargo.toml` only. It is a major version. `Cargo.lock` is not updated. The benchmark code needs changes for the new API and feature set.
- **To land:** change the benchmark code and lock file, or close the PR and add an ignore rule for bincode 3.
- **Move-along action:** do not merge. Close it, or ignore the major version in the Renovate config.
- **Depth:** status only.

## Drafts

#### [#8480](https://github.com/gfx-rs/wgpu/issues/8480): Add `set_web_canvas_size` option. ([@kpreid](https://github.com/kpreid)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI no runs; last update 2025-11-05.
- **State:** stalled
- **Waiting on:** maintainer (decision: add a `SurfaceConfiguration` field defaulting to not resizing the web canvas, "option 1" of [#7938](https://github.com/gfx-rs/wgpu/issues/7938)?)
- **Last activity:** 2025-11-05, kpreid, opened. 366 days. No comments or reviews.
- **CI:** stale
- **Summary:** Adds `SurfaceConfiguration::set_web_canvas_size` (55/-16 lines, 11 files) to stop the infinite canvas resize on WebGPU/WebGL ([#7938](https://github.com/gfx-rs/wgpu/issues/7938), still open). Author says it is untested on web and "do not merge".
- **Move-along action:** decide whether option 1 is the accepted API, then ping kpreid (or close if a different fix for [#7938](https://github.com/gfx-rs/wgpu/issues/7938) is chosen)

#### [#8849](https://github.com/gfx-rs/wgpu/issues/8849): make some error types constructible ([@jgraef](https://github.com/jgraef)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-01-21.
- **State:** stalled
- **Waiting on:** author
- **Last activity:** 2026-01-21, sagudev (collaborator) suggested a generic cloneable `AnyError` wrapper. 289 days.
- **CI:** stale
- **Summary:** Adds constructors for error types so custom backends can return them (42 lines, 3 files). Boxing the custom error breaks `Clone`/`PartialEq`/`serde` derives on `RequestAdapterError`, `RequestDeviceErrorKind`, `CreateSurfaceErrorKind`. Author says a better design is needed.
- **Move-along action:** decide whether a custom-backend error wrapper (`AnyError`-style) is wanted; if not, close

#### [#8954](https://github.com/gfx-rs/wgpu/issues/8954): fix(naga): Fix builtin metal imports ([@madsmtm](https://github.com/madsmtm)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (3 failed); last update 2026-01-28.
- **State:** stalled
- **Waiting on:** maintainer (decision: how to fix `using namespace metal;` removal for old macOS: 1) re-add it and reserve its names, 2) prefix all types with `metal::`, 3) import each used type explicitly)
- **Last activity:** 2026-01-28, madsmtm, asked kvark for input. 282 days. No reply.
- **CI:** stale
- **Summary:** Author tried one approach (94 files, mostly snapshot churn); description says "TODO: Solution?". Helps macOS 10.12 (11 failing tests left with [#8953](https://github.com/gfx-rs/wgpu/issues/8953) applied).
- **Move-along action:** decide which of the three options is acceptable (kvark was asked, no answer); or ping kvark

#### [#9023](https://github.com/gfx-rs/wgpu/issues/9023): Remove layer from superlayer in `Drop` if needed ([@madsmtm](https://github.com/madsmtm)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (49 failed); last update 2026-02-08.
- **State:** early / experiment
- **Waiting on:** author
- **Last activity:** 2026-02-08, madsmtm, opened. 271 days. No comments.
- **CI:** stale
- **Summary:** Fixes the macOS CALayer leak in [#9021](https://github.com/gfx-rs/wgpu/issues/9021) (still open) by removing the layer from its superlayer on `Surface` drop (52/-7 lines, 5 files). Marked "Not yet tested". Clippy and test boxes unchecked.
- **Move-along action:** ping author (is it tested? rebase, then mark ready)

#### [#9053](https://github.com/gfx-rs/wgpu/issues/9053): Host texture copies ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **Reviewed:** 2026-11-06 (the maintainer review of 2026-08-14 and its 12 findings; not checked again against the new commits)
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-24.
- **Verdict:** Status note
- **Release:** effort high; importance low; A large new feature (host-side texture copies on Vulkan, Metal and DX12) with 12 open review findings, and trunk does not need it.
- **Waiting on:** author. The CHANGES_REQUESTED review of 2026-08-14 by cwfitzgerald has no author reply. The PR is still draft and has conflicts.
- **Last activity:** 2026-11-24, inner-daemons, push. The branch now has 4 commits (earlier it had 63 with trunk merges). The first commit is "Add `mapped_at_creation` to `TextureDescriptor`", as the review asked. The next commits add host texture copies and the Metal and Vulkan `HOST_COPY_OPTIMAL` reports.
- **Approvals:** none. cwfitzgerald requested changes (2026-08-14).
- **CI:** green on 66 checks.
- **Summary:** Adds host-side texture copies. On unified-memory GPUs, users can copy to and from textures without a queue and without a staging buffer. Adds a `HOST_VISIBLE` texture usage, a mapped-texture lifecycle like buffer mapping, tests and a CHANGELOG entry. It closes [#8841](https://github.com/gfx-rs/wgpu/issues/8841). [#11089](https://github.com/gfx-rs/wgpu/issues/11089) builds on it and contains its 4 commits.
- **To land:** the author must answer the 12 findings of the review of 2026-08-14 and rebase on trunk. Then a maintainer must review the wgpu-core and HAL code again and test DX12 on hardware.
- **Move-along action:** ask the author to answer the 2026-08-14 review and to rebase. Do not spend review time before that.
- **Depth:** status only.

#### [#9353](https://github.com/gfx-rs/wgpu/issues/9353): fix(wgpu-hal/vk): don't use sequential bindings if pipeline layout is set explicitly ([@dylanblokhuis](https://github.com/dylanblokhuis)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI 1 cancelled jobs; last update 2026-11-15.
- **State:** stalled
- **Waiting on:** maintainer (decision: how passthrough/SPIR-V shaders get explicit binding indices; `bgl::Origin::Derived` is rejected as the switch)
- **Last activity:** 2026-11-15, 5andr0, comment: hit [#9326](https://github.com/gfx-rs/wgpu/issues/9326) with passthrough SPIR-V, and offered an agent-written redraft with an opt-in flag and tests.
- **CI:** unknown (status API empty)
- **Summary:** In Vulkan, keeps user binding indices for explicitly set layouts instead of sequential ones (34/-16 lines, 3 files; labels vulkan, extensions). andyleiserson says explicit BGLs do not imply passthrough shaders and web content must not control this; a layout can serve both Naga and passthrough shaders. No test added. Inner-daemons links it to a future precompiled-shaders API.
- **Move-along action:** decide whether to handle this now (an opt-in flag, e.g. `PRESERVE_BINDING_INDICES`) or wait for the precompiled-shaders API; then close or ping author

#### [#9380](https://github.com/gfx-rs/wgpu/issues/9380): use threadgroup pointers instead of references in metal ([@39ali](https://github.com/39ali)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-07-15.
- **State:** stalled
- **Waiting on:** author
- **Last activity:** 2026-08-12, 39ali (author update; PR updated 2026-08-12). Last human comment 2026-07-15 by inner-daemons asking if the author will return. 86 days since update.
- **CI:** green on 2026-04-21 run (58 check runs seen, codecov re-ran 2026-08-05 green); may be stale against trunk.
- **Summary:** Metal backend uses threadgroup pointers instead of references (296/-203 lines, 16 files), aims to fix [#4500](https://github.com/gfx-rs/wgpu/issues/4500) (still open, driver miscompile of workgroup memory). inner-daemons requires mesh/task shader paths to be covered before landing (thread r3128609110); teoxoy agrees at least that thread must be resolved.
- **Move-along action:** ping author (cover mesh/task shaders, rebase) or decide to split mesh/task shaders into a follow-up issue

#### [#9485](https://github.com/gfx-rs/wgpu/issues/9485): GLES external texture implementation ([@cmeissl](https://github.com/cmeissl)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-08-07.
- **State:** stalled
- **Waiting on:** author (teoxoy requested changes on 2026-06-24; inner-daemons confirmed "waiting on author" on 2026-08-07)
- **Last activity:** 2026-08-07, inner-daemons, pinged author. Author's last comment 2026-06-09. 91 days.
- **CI:** green but stale (all checks pass on a 2026-06-22 run; PR base is old, only codecov re-ran 2026-08-05)
- **Summary:** Adds GLES external texture via OES_EGL_image_external_essl3 (688 additions, 17 files, 3 commits). Open items: address teoxoy's change requests, add the `texture_from_raw_external_oes` helper (teoxoy approved the idea), docs for external sampler use, CHANGELOG.
- **Move-along action:** ping author (or close as inactive if no reply; closes [#4528](https://github.com/gfx-rs/wgpu/issues/4528) and is part of [#4386](https://github.com/gfx-rs/wgpu/issues/4386), so keep unless the author is gone)

#### [#9512](https://github.com/gfx-rs/wgpu/issues/9512): [core] Doc fixes related to mapping callback management ([@jimblandy](https://github.com/jimblandy)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-05-07.
- **State:** close to ready
- **Waiting on:** author (nothing blocks; only the draft flag)
- **Last activity:** 2026-05-07, andyleiserson, approved. PR updated 2026-07-22 (cause not visible). 183 days since approval.
- **CI:** not checked (28 additions, comment-only change)
- **Summary:** Comment-only change (3 files) on mapping callback handling. Already approved by assignee andyleiserson. Base is from May, so it may need a rebase.
- **Move-along action:** ping author to mark ready and rebase, then merge

**CI and status check ([#9512](https://github.com/gfx-rs/wgpu/issues/9512): [core] Doc fixes related to mapping callback management (draft)):**

> - **Open questions from the first pass:** CI not checked; merge state.
> - **Answers:**
>   1. [confirmed] CI: 58 check runs, all success. Head d7a3308. Old run (PR updated 2026-07-22).
>   2. [confirmed] `mergeable_state: dirty` (conflict). Needs a rebase.
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none ("close to ready" stays: green but stale, conflict, still draft)

#### [#9794](https://github.com/gfx-rs/wgpu/issues/9794): Experiment: Port VMA/D3D12MA to Rust in place of existing allocator stack ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (5 failed); last update 2026-08-30.
- **State:** early / experiment
- **Waiting on:** author (needs their time to review and iterate; no reviewer assigned)
- **Last activity:** 2026-08-18, cwfitzgerald, said they still plan to merge it ("I just need to spend time on it"). 80 days. Last update to the PR 2026-08-30 (66 days).
- **CI:** none found in this read (not fetched). They said earlier it passes all tests.
- **Summary:** LLM-assisted Rust port of VMA/D3D12MA to replace gpu-allocator. 12k lines added, 41 files. Body says "Don't merge this".

#### [#9809](https://github.com/gfx-rs/wgpu/issues/9809): Make `WriteOnly` use only volatile writes ([@kpreid](https://github.com/kpreid)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (45 failed); last update 2026-10-09.
- **State:** early / experiment
- **Waiting on:** maintainer (decision: do we want volatile writes in `WriteOnly` at all, given the perf cost and that const-ness depends on an unstable Rust feature, [rust-lang/rust#159094](https://github.com/rust-lang/rust/issues/159094)?)
- **Last activity:** 2026-10-09, kpreid, rebased and restored `const fn`; says "still not sure what we want to do with this PR". 28 days.
- **CI:** red, likely unrelated (nearly all jobs fail, including clippy on all targets, MSRV, doctest, examples; only Test Linux and Test Mac pass). Run is 2026-10-09. Not diagnosed; may be the unstable `const` volatile feature or CI-wide breakage.
- **Summary:** Replaces pointer writes in `WriteOnly` with `write_volatile` for soundness on write-combining memory (part of [#8897](https://github.com/gfx-rs/wgpu/issues/8897)). Small (24 additions, 50 deletions). Cannot merge until the const volatile feature is stable, and no benchmarks exist.
- **Move-along action:** decide whether to merge without `const fn` (as in the first version) or wait for the Rust feature

#### [#9843](https://github.com/gfx-rs/wgpu/issues/9843): Experimental AI slop naga cli rewrite ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI red (1 failed); last update 2026-11-22.
- **Verdict:** Status note
- **Release:** effort high; importance low; A rewrite of naga-cli that the author calls an experiment, and the diff is about 16800 changed lines.
- **Waiting on:** author. The author says the PR is only open to show the diff on GitHub while the CLI work is tested on a local machine.
- **Last activity:** 2026-11-22, inner-daemons, push.
- **Approvals:** none.
- **CI:** the Format & Typos job fails. The diff output in the log is about the formatting of the list in `naga-cli/requested-changes.md`. The PR causes this.
- **Summary:** Rewrites naga-cli with clap, config files and JSON output. Adds serde and schemars derives on naga options, a shared `CommonBackendOptions`, tool hooks for spirv-val, spirv-opt and dxc, and a snapshot test set. The first 4 commits are the commits of [#11055](https://github.com/gfx-rs/wgpu/issues/11055) (naga reflection). It touches `AGENTS.md`, `CLAUDE.md` and `.gitignore`, and it adds design and plan documents. It claims to close [#9065](https://github.com/gfx-rs/wgpu/issues/9065) and [#8867](https://github.com/gfx-rs/wgpu/issues/8867). The description says the code is fully vibe coded. The checklist is empty.
- **To land:** not meant to land as one PR. [#11055](https://github.com/gfx-rs/wgpu/issues/11055) must land first. The author must split the CLI work into reviewable PRs and remove the plan documents and the notes file.
- **Move-along action:** nothing now. Ask the author to close it when the local experiment is finished.
- **Depth:** status only.

#### [#9853](https://github.com/gfx-rs/wgpu/issues/9853): Upstream Bindless Implementation ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (8 failed); last update 2026-08-30.
- **State:** in progress
- **Waiting on:** author. Open: mutable bindings, WGSL bounds checking, tests ("TODO"), full human audit.
- **Last activity:** 2026-08-30 (PR updated, actor not checked). 68 days.
- **CI:** not fetched.
- **Summary:** Partial implementation of the WebGPU bindless proposal with Resource Tables. Closes [#8557](https://github.com/gfx-rs/wgpu/issues/8557). 231 files, 12k lines.

#### [#9863](https://github.com/gfx-rs/wgpu/issues/9863): WIP wgpu-hal: Use `wayland-egl` instead of `wayland-sys` ([@ids1024](https://github.com/ids1024)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (5 failed); last update 2026-07-13.
- **State:** early / experiment
- **Waiting on:** other (upstream wayland-rs release, [Smithay/wayland-rs#900](https://github.com/Smithay/wayland-rs/issues/900))
- **Last activity:** 2026-07-13, ids1024, opened. No comments or reviews. 116 days.
- **CI:** not checked
- **Summary:** Swaps `wayland-sys` for the `wayland-egl` crate in wgpu-hal (62 additions, 3 files). Depends on the next wayland-rs release. Checklist is empty.
- **Move-along action:** nothing (blocked upstream; check whether wayland-rs has released and ask the author if still wanted)

#### [#9888](https://github.com/gfx-rs/wgpu/issues/9888): Add an example that provokes VUID-vkAcquireNextImageKHR-semaphore-01286 ([@jimblandy](https://github.com/jimblandy)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-07-29.
- **State:** stalled
- **Waiting on:** maintainer (decision: do we merge bug-repro examples that CI cannot run?)
- **Last activity:** 2026-07-29, kpreid, review comment. 100 days.
- **CI:** not checked
- **Summary:** Adds a Vulkan example (261 lines, 3 files) that shows a validation-layer error. ErichDonGubler requested changes (use a regression test or an issue MRE). jimblandy agreed it needs to become a test. inner-daemons argued the example form is right because surface/swapchain cases cannot run in CI.
- **Move-along action:** decide the policy on repro examples; then tell the author, or close (the underlying bug may be tracked elsewhere)

#### [#9894](https://github.com/gfx-rs/wgpu/issues/9894): Expect pass: `wgpu_gpu::clear_texture::clear_texture_uncompressed` ([@jimblandy](https://github.com/jimblandy)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI red (3 failed); last update 2026-07-21.
- **State:** in progress
- **Waiting on:** other (depends on [#9903](https://github.com/gfx-rs/wgpu/issues/9903), which is merged on 2026-07-20; author must rebase and re-run CI)
- **Last activity:** 2026-07-18, jimblandy, confirmed the test fails on Mesa 25.2.7 and passes on 26.0.3. 111 days.
- **CI:** stale (earlier run failed on llvmpipe Mesa 25.2.7; [#9903](https://github.com/gfx-rs/wgpu/issues/9903) has since updated CI Mesa)
- **Summary:** Removes the GL `expect_fail` for one test (1 addition, 11 deletions). Prerequisite [#9903](https://github.com/gfx-rs/wgpu/issues/9903) (Mesa 26.1.3 in CI) is merged, so this should now pass after a rebase.
- **Move-along action:** ping author to rebase, confirm CI is green, mark ready, then review

**CI and status check ([#9894](https://github.com/gfx-rs/wgpu/issues/9894): Expect pass: `wgpu_gpu::clear_texture::clear_texture_uncompressed` (draft)):**

> - **Open questions from the first pass:** CI state; conflict state.
> - **Answers:**
>   1. [confirmed] Red on the old head: 59 runs, 56 success, 3 failure: Test Linux x86_64, Test WebAssembly, Test Windows x86_64 (2026-07-21). Each ends with "exit code 1". Logs are expired (HTTP 410).
>   2. [unknown] Cause. The first pass says the run was on llvmpipe Mesa 25.2.7, before [#9903](https://github.com/gfx-rs/wgpu/issues/9903) moved CI to Mesa 26.1.3. That matches 3 test failures, but I cannot see the logs. Test WebAssembly and Test Windows failing too is not explained by a Linux GL change; this needs a fresh run.
>   3. [confirmed] `blocked`, `mergeable: true`. No conflict. CI on the head predates [#9903](https://github.com/gfx-rs/wgpu/issues/9903), so a rebase is still needed to get a valid result.
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none

#### [#9909](https://github.com/gfx-rs/wgpu/issues/9909): [hal vulkan] Clean up Vulkan Validation Layer callback ([@jimblandy](https://github.com/jimblandy)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI red (34 failed); last update 2026-07-27.
- **State:** close to ready
- **Waiting on:** author (only the draft flag; CI to re-run)
- **Last activity:** 2026-07-27, inner-daemons, approved (ErichDonGubler approved 2026-07-20 with "minus CI being aang-y"). 102 days.
- **CI:** red, likely unrelated (run of 2026-07-19: most jobs fail, including clippy on all native targets, MSRV, doctest, tests; passes only format, wasm, deny, miri). Same pattern as [#9809](https://github.com/gfx-rs/wgpu/issues/9809), so probably a CI-wide problem at those times. Stale; not diagnosed.
- **Summary:** Removes suppressions for VUIDs 01912, 04627, 00184 (upstream fixed over a year ago) and fixes comment typos (2 additions, 38 deletions). Two approvals. The risk is that removing suppressions exposes validation errors in CI; it needs a fresh green run.
- **Move-along action:** ping author to rebase, mark ready, and get a green CI run; then merge

**CI and status check ([#9909](https://github.com/gfx-rs/wgpu/issues/9909): [hal vulkan] Clean up Vulkan Validation Layer callback (draft)):**

> - **Open questions from the first pass:** CI state; conflict state.
> - **Answers:**
>   1. [confirmed] Red: 59 runs, 34 failure and 25 success. Failures include Clippy on all native targets, Core and wgpu MSRV checks, Doctest, Test Linux/Mac/Windows, API Operation/Validation, Other, 01-hello-compute, 02-hello-window. Check runs date from 2026-07-19.
>   2. [unknown] Cause. The failing jobs ran about 40 s each (for example job 88232550675, Clippy Linux x86_64: 20:13:52 to 20:14:31) and ended with "Process completed with exit code 101" (a cargo error). Logs are expired (HTTP 410). A 40 s exit-101 on every build job points to a build or toolchain problem, not a test failure, but I cannot confirm. This head touches only HAL Vulkan suppressions (2 additions, 38 deletions).
>   3. [confirmed] `mergeable_state: blocked`, `mergeable: true`. No conflict.
> - **New findings:** none
> - **Verdict change:** none ("close to ready" holds only after a fresh CI run on a current base)
> - **Move-along action change:** none

#### [#9975](https://github.com/gfx-rs/wgpu/issues/9975): Add `textureSampleLevel:sampled_{1,2,3}d` coverage in CTS ([@ErichDonGubler](https://github.com/ErichDonGubler)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI 1 cancelled jobs; last update 2026-08-05.
- **State:** stalled
- **Waiting on:** author
- **Last activity:** 2026-08-05, ErichDonGubler, push (93 days). No comments or reviews.
- **CI:** stale (2026-08-05). All green except "Other Windows x86_64", which was cancelled after the 6 hour timeout.
- **Summary:** Adds 3 lines to one file to enable these CTS cases. The description says macOS CTS "Other" takes about 30 min and the Windows run is "massively long" and times out at 6 h. Coupled to issue [#9974](https://github.com/gfx-rs/wgpu/issues/9974) and motivated by [#9951](https://github.com/gfx-rs/wgpu/issues/9951).
- **Move-along action:** decide whether the CTS time budget allows this (it blocks on CI cost); if not, close. Otherwise ping author.

#### [#10008](https://github.com/gfx-rs/wgpu/issues/10008): Add CTS coverage for `maxStorage{Buffer,Texture}sIn{Vertex,Fragment}Stage` limits ([@ErichDonGubler](https://github.com/ErichDonGubler)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-09-07.
- **State:** in progress
- **Waiting on:** unclear (coupled to [#10006](https://github.com/gfx-rs/wgpu/issues/10006) and [#9974](https://github.com/gfx-rs/wgpu/issues/9974), both issues; state unknown to me)
- **Last activity:** 2026-09-07, ErichDonGubler, push (60 days). No comments or reviews.
- **CI:** green (2026-09-07). Windows "Other" passed here, in 23 min.
- **Summary:** A 7-line CTS change. Resolves [#10007](https://github.com/gfx-rs/wgpu/issues/10007). Draft because of its coupling to [#10006](https://github.com/gfx-rs/wgpu/issues/10006) and [#9974](https://github.com/gfx-rs/wgpu/issues/9974).
- **Move-along action:** ping author (ask what blocks leaving draft; CI is green and the change is tiny).

**CI and status check ([#10008](https://github.com/gfx-rs/wgpu/issues/10008): Add CTS coverage for `maxStorage{Buffer,Texture}sIn{Vertex,Fragment}Stage` limits (draft)):**

> - **Open questions from the first pass:** CI state; conflict state.
> - **Answers:**
>   1. [confirmed] 63 runs, all success. Head a31d2fb (2026-09-07).
>   2. [confirmed] `blocked`, `mergeable: true`. No conflict.
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none

#### [#10016](https://github.com/gfx-rs/wgpu/issues/10016): Emit spec-compliant SPIR-V under the Vulkan memory model, volatile support in MSL ([@kvark](https://github.com/kvark)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-09-27.
- **Verdict:** Draft: stalled
- **Waiting on:** maintainer (cwfitzgerald must decide on scope) and then author
- **CI:** green on head `c0b23d1` (2026-09-27). The PR is `dirty` (merge conflicts with trunk).
- **Summary:** Makes the SPIR-V writer follow the Vulkan memory model when a module uses cooperative matrices, or when the new `spv::Options::use_vulkan_memory_model` is set. It adds NonPrivatePointer and MakeAvailable/Visible operands, QueueFamily scopes, and Coherent/Volatile as per-access operands. It adds an `enable wgpu_memory_fence;` extension (`storageFence()` / `workgroupFence()`), `@volatile` / `@coherent` support in MSL, and changes the Vulkan adapter in wgpu-hal. Closes [#8805](https://github.com/gfx-rs/wgpu/issues/8805). Status: kvark converted it to draft on 2026-09-27 after inner-daemons' second review. The fix commits were pushed the same day, and nothing has happened since (about 6 weeks). kvark cross-referenced it from other PRs on 2026-10-13/14 ([#10596](https://github.com/gfx-rs/wgpu/issues/10596)'s bf16 tests check VMM output for cooperative matrices, so the two PRs overlap).
- **Findings:**
  1. [high] Scope dispute is unresolved: inner-daemons wants VMM split from the MSL volatile/coherent and fence work ("very big step ... warrants much closer scrutiny") and left the decision to cwfitzgerald. kvark wants to land them together (and offered `doc(hidden)` on the option). This decision blocks everything else.
  2. [medium] Unresolved thread `naga/src/back/spv/image.rs:1403`: under VMM, `OpImageRead` / `OpImageWrite` have no `NonPrivateTexel` / `MakeTexel{Available,Visible}` operands. So storage-texture communication stays undefined, and "Closes [#8805](https://github.com/gfx-rs/wgpu/issues/8805)" overstates what the PR does.
  3. [medium] Unresolved threads on fence uniformity (`naga/src/valid/analyzer.rs:947`, `naga/src/back/wgsl/writer.rs:1133`): kvark agreed to remove the MSL fence and the WGSL-out path. The threads are still open, so check that the last push did this.
  4. [medium] The unresolved (outdated) thread on `naga/src/back/msl/writer.rs` says that SPIR-V-parsed shaders with any `OpMemoryBarrier` can no longer be compiled to MSL, which would be a regression. It is outdated but still open; confirm that it is fixed.
  5. [low] The change affects SPIR-V output for all existing cooperative-matrix modules and wgpu-hal Vulkan device setup, so it needs a GPU test run before it lands.
- **To land:** maintainer decision on splitting VMM; author rebases, resolves the open threads (image operands or downgrade "Closes", fence uniformity, MSL `OpMemoryBarrier` regression), and marks the PR ready.
- **Depth:** status note only (not reviewed). I read the description, commits, all comments and review threads, the file list and CI.

#### [#10282](https://github.com/gfx-rs/wgpu/issues/10282): Change WebGPU backend panics to error callback insertion ([@Wumpf](https://github.com/Wumpf)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (1 failed); last update 2026-09-08.
- **State:** early / experiment
- **Waiting on:** author
- **Last activity:** 2026-09-08, Wumpf, opened (59 days). No comments or reviews.
- **CI:** red, probably unrelated to logic: only "Format & Typos" failed; all other jobs green (2026-09-08).
- **Summary:** Replaces panics in the WebGPU backend with synthetic errors injected through the error scope and uncaptured-error callbacks (+1076/-222, 5 files). Would fix [#8005](https://github.com/gfx-rs/wgpu/issues/8005) and [#9710](https://github.com/gfx-rs/wgpu/issues/9710). The description's TODO list is open: testing ("WIP"), commit splitting, self-review, and whether the poisoning always works.
- **Move-along action:** ping author (status after 59 days; still wanted?). Maintainer decision later: is synthetic-error injection an accepted design?

#### [#10304](https://github.com/gfx-rs/wgpu/issues/10304): Extension API proposal ([@andyleiserson](https://github.com/andyleiserson)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI red (50 failed); last update 2026-10-27.
- **State:** close to ready (as a proposal; the author will split out the actual change)
- **Waiting on:** author (split the infrastructure into a separate PR, per jimblandy's comment on 2026-10-22)
- **Last activity:** 2026-10-22, jimblandy, "I think we should go with this" and said andyleiserson will split it out (15 days). Author's last push 2026-10-28 (9 days).
- **CI:** red (2026-10-28), nearly all jobs failed within 1-3 minutes, which looks like a build/config failure from a rebase; I did not read logs. Format & Typos also failed.
- **Summary:** Proposes an extension API for passing backend (hal) data through wgpu-core, to be used first for a DX12 adapter LUID filter wanted by Firefox ([#9932](https://github.com/gfx-rs/wgpu/issues/9932), [#10011](https://github.com/gfx-rs/wgpu/issues/10011)). Later commits show other uses (swapchain hooks, present timing, device-creation callbacks, `create_texture_from_raw`). Maintainers agreed on the direction in the maintainers meeting and in comments. Open design questions: `Any` needing `'static`, naming, serde compatibility.
- **Move-along action:** nothing (author is active and has agreed to split it). Maintainer may state final approval on the direction if not already done.

#### [#10354](https://github.com/gfx-rs/wgpu/issues/10354): Add fern log capture and test shader debugPrintf output ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-13
- **State (2026-11-30):** draft; mergeable; CI red (1 failed); last update 2026-11-13.
- **Verdict:** Status note
- **Waiting on:** author. The PR still depends on [#9389](https://github.com/gfx-rs/wgpu/issues/9389) (Depends-On). Mergify said the dependency is satisfied on 09-15.
- **Last activity:** 2026-11-13, cwfitzgerald, push. 0 days.
- **Approvals:** none
- **CI:** red (1 fail, 64 pass). `Test Mac aarch64` fails in `wgpu_gpu::debug_printf::debug_printf_output` on Metal (Apple Paravirtual device). The shader messages "invocation=0 value=7" and three more did not arrive: "timed out waiting on channel". This is a failure of the new test on the CI runner and not an infrastructure error. Mergeable.
- **Summary:** Adds fern log capture to the GPU test harness and a test for shader debugPrintf output. It is draft work.
- **Findings:** none (status only)
- **To land:** decide if Metal on the CI runner supports debugPrintf; expect the failure on Metal or skip it there; undraft; get a review.
- **Move-along action:** Decide how to handle debugPrintf on Metal CI (expected failure or skip), then undraft.
- **Depth:** status only

#### [#10355](https://github.com/gfx-rs/wgpu/issues/10355): Naga inline pass ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-23.
- **Verdict:** Status note
- **Release:** effort high; importance low; The author marks it as experimental, and it needs [#10409](https://github.com/gfx-rs/wgpu/issues/10409) and [#11045](https://github.com/gfx-rs/wgpu/issues/11045) first.
- **Waiting on:** author. [#10409](https://github.com/gfx-rs/wgpu/issues/10409) must land first. [#10409](https://github.com/gfx-rs/wgpu/issues/10409) itself is draft.
- **Last activity:** 2026-11-23, inner-daemons, push.
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** Adds a naga inlining pass with the strategies `Never`, `Always` and a SPIR-V one. The SPIR-V strategy inlines a call only when this makes the unrestricted-pointer-parameters language extension possible. It closes [#5158](https://github.com/gfx-rs/wgpu/issues/5158) and [#8976](https://github.com/gfx-rs/wgpu/issues/8976). The PR holds the 14 commits of [#10409](https://github.com/gfx-rs/wgpu/issues/10409) and 4 own commits (the inline pass, tests for the language extension, CTS tests, a test for a callee after its caller). The description has open design questions (an instance flag, and whether `Always` helps driver compile time) and has no LLM-use section.
- **To land:** [#11045](https://github.com/gfx-rs/wgpu/issues/11045) and [#10409](https://github.com/gfx-rs/wgpu/issues/10409) must land first. The author must undraft. A maintainer must decide on the strategy option.
- **Move-along action:** decide if an inline pass with a strategy option is a direction you want. Review it after [#10409](https://github.com/gfx-rs/wgpu/issues/10409).
- **Depth:** status only.

#### [#10396](https://github.com/gfx-rs/wgpu/issues/10396): Update repository MSRV values together with Renovate ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-09-18.
- **State:** early / experiment
- **Waiting on:** author. Open: the description is still the empty template and checklist is unchecked. Merge state is "blocked".
- **Last activity:** 2026-09-18, opened (3 files, 244 lines). 49 days.
- **CI:** not fetched.
- **Summary:** Makes Renovate update the repo MSRV values together.

#### [#10403](https://github.com/gfx-rs/wgpu/issues/10403): gles: Support `DownlevelFlags::DEPTH_BIAS_CLAMP` ([@evilpie](https://github.com/evilpie)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI red (43 failed); last update 2026-10-24.
- **State:** stalled
- **Waiting on:** other (upstream: new `glow` release with [grovesNL/glow#371](https://github.com/grovesNL/glow/issues/371), and [wasm-bindgen#5336](https://github.com/wasm-bindgen/wasm-bindgen/issues/5336)). Not a maintainer decision.
- **Last activity:** 2026-10-24, evilpie: "Just waiting for a new release of `glow` now." 13 days.
- **CI:** red and stale. Last run 2026-09-19. Most jobs (clippy, MSRV, tests) failed within about one minute, most likely because of the unreleased glow/wasm-bindgen dependencies. Not verified. Base is old.
- **Summary:** Small change (3 files, +19/-1) that exposes depth bias clamp on GLES. Description is the empty template. No review so far.
- **Move-along action:** nothing (blocked upstream). Optionally ask whether glow 371 is on a release path.

#### [#10409](https://github.com/gfx-rs/wgpu/issues/10409): Naga IR transformation pass infrastructure ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-23.
- **Verdict:** Status note
- **Release:** effort high; importance low; It is infrastructure for later passes, with no user-visible fix, and it changes the API of every naga backend.
- **Waiting on:** author, to undraft. [#11045](https://github.com/gfx-rs/wgpu/issues/11045) must land first (the first commit is the [#11045](https://github.com/gfx-rs/wgpu/issues/11045) change). A maintainer must then review it.
- **Last activity:** 2026-11-30, inner-daemons, PR updated. The last commit is from 2026-11-23.
- **Approvals:** none.
- **CI:** green on 66 checks. The Mac jobs now run and pass.
- **Summary:** Adds the base for naga IR passes. Backends take an owned module, validate it themselves, and run passes through a shared emitter and a compact option. The compaction pass can reorder expressions, including forward references. The GLSL backend reports reflection by binding and not by handle. It closes [#10130](https://github.com/gfx-rs/wgpu/issues/10130). Description lists it as needed by [#11046](https://github.com/gfx-rs/wgpu/issues/11046), [#10355](https://github.com/gfx-rs/wgpu/issues/10355) and [#11070](https://github.com/gfx-rs/wgpu/issues/11070). The PR holds the 3 commits of [#11079](https://github.com/gfx-rs/wgpu/issues/11079), 6 compact commits and 5 pass-infrastructure commits (14 commits). The description says all code is LLM written and reviewed line by line. The snapshot run time grows because each backend validates again.
- **To land:** [#11045](https://github.com/gfx-rs/wgpu/issues/11045) must land first. The author must undraft. A maintainer must decide if the extra validation time and the compaction cost are acceptable.
- **Move-along action:** ask the author to undraft when [#11045](https://github.com/gfx-rs/wgpu/issues/11045) has landed. This is the root of the naga pass stack, so review it before the other stack PRs.
- **Depth:** status only.

#### [#10673](https://github.com/gfx-rs/wgpu/issues/10673): fix(metal): allocate threadgroup memory for passthrough shaders ([@lexoliu](https://github.com/lexoliu)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-29.
- **Verdict:** Status note
- **Release:** effort low; importance low; The author wants it only as a fallback, because [#10800](https://github.com/gfx-rs/wgpu/issues/10800) covers the author's use case and [#10800](https://github.com/gfx-rs/wgpu/issues/10800) is still open.
- **Waiting on:** [#10800](https://github.com/gfx-rs/wgpu/issues/10800) (inner-daemons, ready, not merged). The author marked this PR as draft on 2026-11-29 until [#10800](https://github.com/gfx-rs/wgpu/issues/10800) lands.
- **Last activity:** 2026-11-29, lexoliu, comment: the shaders are compiled offline with Naga, so [#10800](https://github.com/gfx-rs/wgpu/issues/10800) covers their use case; the PR is draft until [#10800](https://github.com/gfx-rs/wgpu/issues/10800) lands.
- **Approvals:** inner-daemons (2026-10-20, before the alternative [#10800](https://github.com/gfx-rs/wgpu/issues/10800) was proposed).
- **CI:** green on 67 checks.
- **Summary:** Adds `workgroup_memory_sizes` to `PassthroughShaderEntryPoint` (a breaking public field) and passes the sizes to `setThreadgroupMemoryLength` for Metal passthrough shaders. This is a partial fix for [#8330](https://github.com/gfx-rs/wgpu/issues/8330). inner-daemons prefers [#10800](https://github.com/gfx-rs/wgpu/issues/10800), which removes `wg_memory_sizes` and makes naga write static threadgroup memory.
- **To land:** not meant to land if [#10800](https://github.com/gfx-rs/wgpu/issues/10800) lands. If [#10800](https://github.com/gfx-rs/wgpu/issues/10800) does not land, the author must rebase and the breaking field needs a decision.
- **Move-along action:** review [#10800](https://github.com/gfx-rs/wgpu/issues/10800). Close this PR with thanks when [#10800](https://github.com/gfx-rs/wgpu/issues/10800) has merged.
- **Depth:** status only.

#### [#10774](https://github.com/gfx-rs/wgpu/issues/10774): [naga] Implement vec2 <-> u32 bitcasts ([@DouglasDwyer](https://github.com/DouglasDwyer)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-10-28.
- **State:** stalled
- **Waiting on:** author
- **Last activity:** 2026-10-28, DouglasDwyer, PR created. 9 days.
- **CI:** not checked. PR has merge conflicts. Depends on [#10613](https://github.com/gfx-rs/wgpu/issues/10613) (not checked).
- **Summary:** Adds i16/u16 vector to 32-bit bitcasts in frontends and backends (GLSL returns an error). 78 files, +2336/-653. Related to [#8896](https://github.com/gfx-rs/wgpu/issues/8896). Description has template text left in, "self-reviewed" and "description has enough context" unchecked. No comments or reviews.
- **Move-along action:** ping author (rebase after [#10613](https://github.com/gfx-rs/wgpu/issues/10613), finish description and self-review); close if no answer.

#### [#10783](https://github.com/gfx-rs/wgpu/issues/10783): Cover limit checks for workgroup storage size per-variable rounding in CTS ([@ErichDonGubler](https://github.com/ErichDonGubler)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; mergeable; CI red (3 failed); last update 2026-11-18.
- **State:** stalled (blocked on upstream)
- **Waiting on:** other (gpuweb/cts PR 4723 merge and a CTS revendor), then author
- **Last activity:** 2026-10-30, ErichDonGubler, comment that CI failures are expected. 7 days. (PR updated 2026-11-05, probably a CI re-run or push.)
- **CI:** red, expected per author. Partial view (8 of 69 runs) showed passes. PR has merge conflicts.
- **Summary:** Adds CTS coverage for [#9732](https://github.com/gfx-rs/wgpu/issues/9732). 5 files, +48/-10. The new CTS path does not exist in the vendored CTS yet.
- **Move-along action:** nothing until the CTS PR lands; then ping author to revendor and rebase.

#### [#10790](https://github.com/gfx-rs/wgpu/issues/10790): [d3d12] Use the driver-reported size for committed texture allocations ([@navkagleb](https://github.com/navkagleb)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI 10 cancelled jobs; last update 2026-10-30.
- **State:** close to ready
- **Waiting on:** maintainer (decision: is the breaking change to `dx12::Device::texture_from_raw`, which now takes `&self`, acceptable? The author asks this in the body). The author may also just need to undraft.
- **Last activity:** 2026-10-30, navkagleb, opened. 7 days. No comments or reviews.
- **CI:** green (the cancelled macOS jobs and a few others were cancelled, not failed).
- **Summary:** Fixes [#10113](https://github.com/gfx-rs/wgpu/issues/10113). D3D12 committed textures used a one-mip size estimate, so the `texture_memory` counter was too low. It now uses the driver-reported size. 4 files, +35/-9, changelog added. Tested only with the halmark example.
- **Move-along action:** decide whether the `texture_from_raw` signature change is acceptable, then tell the author to undraft.

**CI and status check ([#10790](https://github.com/gfx-rs/wgpu/issues/10790): [d3d12] Use the driver-reported size for committed texture allocations (draft)):**

> - **Open questions from the first pass:** CI state; conflict state.
> - **Answers:**
>   1. [confirmed] 67 runs: 55 success, 2 neutral, 10 cancelled. The cancelled set is the same 10 macOS jobs as [#10409](https://github.com/gfx-rs/wgpu/issues/10409). No failure.
>   2. [confirmed] `blocked`, `mergeable: true`. No conflict.
> - **New findings:** none
> - **Verdict change:** none
> - **Move-along action change:** none (rerun the Mac jobs before landing)

#### [#10803](https://github.com/gfx-rs/wgpu/issues/10803): Document more features with their own documentation modules in wgpu. ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort low; importance low; Documentation only.
- **Waiting on:** author.
- **Last activity:** 2026-11-21, inner-daemons, push (4 commits; the multiview documentation moved to [#10804](https://github.com/gfx-rs/wgpu/issues/10804)).
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Adds documentation modules for features such as barycentrics per vertex, binding arrays, coherent and volatile buffers, passthrough precompiled shaders and the pipeline cache. 7 files, about 110 changed lines. It works towards [#9647](https://github.com/gfx-rs/wgpu/issues/9647). The author plans to write the text by hand and check it with Claude before undrafting. The testing section says "None".
- **To land:** the author must finish and undraft the text. One review for the text.
- **Move-along action:** nothing (the author is active).
- **Depth:** status only.

#### [#10804](https://github.com/gfx-rs/wgpu/issues/10804): Multiview fixes ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI red (1 failed); last update 2026-11-22.
- **Verdict:** Status note
- **Release:** effort high; importance high; It includes the wgpu-core fix for multiview layers that expose uninitialized memory (it overlaps with [#11051](https://github.com/gfx-rs/wgpu/issues/11051)), but it is a 57-file branch with GLES and Metal work and it conflicts with trunk.
- **Waiting on:** author, to rebase, to fix the failing test and to split the PR.
- **Last activity:** 2026-11-22, inner-daemons, push (14 commits).
- **Approvals:** none.
- **CI:** the Test Linux x86_64 job fails. The log shows a large JSON diff of texture format capabilities (astc formats). The cause is not traced. The PR probably causes it.
- **Summary:** Claude-written fixes for multiview. It renames `multiview` to `multiview_mask` on mesh pipelines, fixes mask validation in wgpu-core, tracks zero initialization of multiview attachments for each layer, uses `GL_OVR_multiview2` for GLSL, supports multiview on native GL, supports selective multiview and mesh-shader multiview on Metal, and uses one query slot for each view. It has a CHANGELOG entry and 57 files (about 2050 changed lines). The description says "Existing" for testing. It split from [#10803](https://github.com/gfx-rs/wgpu/issues/10803).
- **To land:** rebase, fix the Linux test, split the PR by area (core, GLES, Metal, docs), and decide with [#11051](https://github.com/gfx-rs/wgpu/issues/11051) which PR keeps the multiview layer tracking in wgpu-core and the DX12 change. Then a full review of the wgpu-core and HAL code.
- **Move-along action:** ask the author to rebase and split. Decide between this PR and [#11051](https://github.com/gfx-rs/wgpu/issues/11051) for the per-layer initialization fix.
- **Depth:** status only.

#### [#10806](https://github.com/gfx-rs/wgpu/issues/10806): Passthrough shaders rework master ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI red (1 failed); last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort high; importance low; The author says it is a "don't merge" master PR for an API rework.
- **Waiting on:** author.
- **Last activity:** 2026-11-21, inner-daemons, push (3 commits).
- **Approvals:** none.
- **CI:** the Format & Typos job fails on the typo `afte` (should be `after`), two times. The PR causes this.
- **Summary:** Prototype of a new passthrough shader API in wgpu-types, with a new `passthrough.rs`, feature changes and documentation. 5 files, about 560 changed lines. The author plans to split parts off. The description closes [#9052](https://github.com/gfx-rs/wgpu/issues/9052) and says the quality standards for LLM use are lower. It has a broken "Closes" line.
- **To land:** not meant to land. Review only the PRs that are split off.
- **Move-along action:** nothing.
- **Depth:** status only.

#### [#10852](https://github.com/gfx-rs/wgpu/issues/10852): ci: tolerate transient download failures in the merge queue ([@matthargett](https://github.com/matthargett)) [draft]
- **Reviewed:** 2026-11-06
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-05.
- **State:** in progress
- **Waiting on:** maintainer (decision: is the scope wanted?). The body is one sentence about retries, but the diff adds a new checksum-pinned `download-release` action with a Python script, a Python test file run in CI, curl timeouts, and `max_checks_retries: 1` in the Mergify queue rules. The author says it may not fix the flakiness.
- **Last activity:** 2026-11-05, matthargett, pushed (5 commits). 1 day. No comments or reviews.
- **CI:** green.
- **Summary:** Makes CI downloads (DXC, Mesa, Vulkan SDK, WARP, Agility SDK, Dota2 shaders) fail hard and retry, and retries merge queue checks once. 11 files, +385/-18.
- **Move-along action:** decide whether to accept the new action and the Mergify retry change, or ask for a smaller PR. Review if yes.

Problems: no rate-limit errors. I did not fetch CI for [#9794](https://github.com/gfx-rs/wgpu/issues/9794), [#9853](https://github.com/gfx-rs/wgpu/issues/9853), [#10354](https://github.com/gfx-rs/wgpu/issues/10354) and [#10396](https://github.com/gfx-rs/wgpu/issues/10396), and I did not read the comment or review timelines for [#9853](https://github.com/gfx-rs/wgpu/issues/9853) and [#10396](https://github.com/gfx-rs/wgpu/issues/10396) (the first call showed no comments count; [#9853](https://github.com/gfx-rs/wgpu/issues/9853) has no comment count and [#10396](https://github.com/gfx-rs/wgpu/issues/10396) none). "Last activity" for [#9853](https://github.com/gfx-rs/wgpu/issues/9853) and [#10354](https://github.com/gfx-rs/wgpu/issues/10354) is the PR updated_at time, not a confirmed human action.

#### [#10983](https://github.com/gfx-rs/wgpu/issues/10983): Add changelog fragment tooling ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-18.
- **Verdict:** Status note
- **Waiting on:** author (mark ready), then inner-daemons (review requested on 2026-11-18).
- **Last activity:** 2026-11-18, cwfitzgerald, force-push (one commit, `814696e3e`) and review request to inner-daemons.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** green (66 pass, 1 skipped).
- **Summary:** Adds `xtask changelog` tooling to create, preview and assemble changelog fragments (`xtask/src/changelog/fragments.rs`, about 900 lines), and changes `.github/workflows/changelog.yml`. v31.0.0 still uses `CHANGELOG.md`. Connects to [#3683](https://github.com/gfx-rs/wgpu/issues/3683).
- **Findings:** none (status only). Disclosure: both agent boxes are checked; the LLM section says GPT-6 implemented and tested it and drafted the description, and GPT-6 Astra ran two adversarial review passes. The self-review box is unchecked.
- **To land:** check the self-review box; mark ready; one approval. It can land before the release, because v31 keeps the current workflow.
- **Move-along action:** Self-review, check the box, and mark it ready.
- **Depth:** status only

#### [#10984](https://github.com/gfx-rs/wgpu/issues/10984): Switch to changelog fragments after v31 ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **Reviewed:** 2026-11-18
- **State (2026-11-30):** draft; mergeable; CI red (1 failed); last update 2026-11-18.
- **Verdict:** Status note
- **Waiting on:** v31.0.0 release, then the author (rebase and mark ready). Depends on [#10983](https://github.com/gfx-rs/wgpu/issues/10983). inner-daemons has a review request (2026-11-18).
- **Last activity:** 2026-11-18, cwfitzgerald, force-push and review request to inner-daemons.
- **Approvals:** none (review decision REVIEW_REQUIRED)
- **CI:** red (1 failed). `Test Mac aarch64` fails in `wgpu_gpu::poll::wait_on_submission_with_timeout` on Metal (Apple Paravirtual device): `PollType::Wait` with a 1 s timeout returned `Timeout` (`tests/tests/wgpu-gpu/poll.rs:273`). The PR changes only changelog tooling and docs, and [#10983](https://github.com/gfx-rs/wgpu/issues/10983) with the same first commit is green. So the failure is from the infrastructure (a slow paravirtual Mac runner), not the PR.
- **Summary:** Second commit on top of [#10983](https://github.com/gfx-rs/wgpu/issues/10983). Switches CI to fragments, adds `changelog.d/README.md`, updates `docs/release-checklist.md`, and removes the old `CHANGELOG.md` checks from `xtask/src/changelog.rs`. The plan is to rebase after v31.0.0 and cherry-pick the cutover onto the v31 release branch.
- **Findings:** none (status only). Disclosure: both agent boxes are checked; GPT-6 and GPT-6 Astra implemented it and GPT-6 drafted the description. The self-review box is checked.
- **To land:** land [#10983](https://github.com/gfx-rs/wgpu/issues/10983); release v31.0.0; rebase; rerun CI; one approval. By design it lands after the release.
- **Move-along action:** None until v31.0.0 ships.
- **Depth:** status only

#### [#11037](https://github.com/gfx-rs/wgpu/issues/11037): fix(naga): Move vector flattening from IR to frontends ([@andyleiserson](https://github.com/andyleiserson)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-20.
- **Verdict:** Status note
- **Release:** effort high; importance high; It fixes invalid SPIR-V output (a Firefox bug) and wrong constant evaluation in naga, but the diff is large and conflicts with trunk.
- **Waiting on:** author. The author says the review is not complete and opened it as draft. It has conflicts.
- **Last activity:** 2026-11-20, andyleiserson, opened.
- **Approvals:** none.
- **CI:** green on 66 checks (run before the conflicts).
- **Summary:** Moves the flattening of vector constructor arguments out of the naga IR and into the frontends. This fixes three bugs: invalid SPIR-V with flattening inside `OpConstantComposite`, wrong constant evaluation of `vec4(vec2<i32>(), 3, 4)[1]`, and wrong flattening of GLSL initializer lists. It is an alternative to [#9940](https://github.com/gfx-rs/wgpu/issues/9940). 100+ files (the list is cut), about 8350 changed lines, mostly snapshots, and a CHANGELOG entry. The description says an LLM implemented it, and the author wants to review it again. The agent-disclosure boxes are empty.
- **To land:** rebase, the author reviews the code and undrafts, then a full naga review.
- **Move-along action:** ask the author when the PR leaves draft. Decide between this PR and [#9940](https://github.com/gfx-rs/wgpu/issues/9940).
- **Depth:** status only.

#### [#11046](https://github.com/gfx-rs/wgpu/issues/11046): Naga zero init pass ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-23.
- **Verdict:** Status note
- **Release:** effort high; importance low; It is a rework of workgroup zero initialization in all naga backends, and it needs a stack of three open PRs.
- **Waiting on:** author. [#10409](https://github.com/gfx-rs/wgpu/issues/10409), [#11058](https://github.com/gfx-rs/wgpu/issues/11058) and [#11045](https://github.com/gfx-rs/wgpu/issues/11045) must land first.
- **Last activity:** 2026-11-23, inner-daemons, push. 2026-11-21, matthargett (contributor), comment: a test report from an Adreno 540 device with 19 stress shaders on the SPIR-V polyfill path, compared with [#10990](https://github.com/gfx-rs/wgpu/issues/10990).
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** Adds one naga pass for workgroup zero initialization. The SPIR-V, HLSL, MSL and GLSL backends use it. Adds `Statement::NonAtomicStore` for atomics, snapshots and unit tests. It closes [#10456](https://github.com/gfx-rs/wgpu/issues/10456). The PR holds the 14 commits of [#10409](https://github.com/gfx-rs/wgpu/issues/10409), the 1 commit of [#11058](https://github.com/gfx-rs/wgpu/issues/11058) and 9 own commits (25 commits). It changes about 7080 lines and has a CHANGELOG entry. The description says the idea is the author's and the code is LLM code that the author read before undrafting. The self-review box is not checked. [#10990](https://github.com/gfx-rs/wgpu/issues/10990) is another zero-init PR; matthargett tested both.
- **To land:** the PRs below it must land first. Then the author must undraft, and a naga maintainer must review the new IR statement and all four backends. A decision between this PR and [#10990](https://github.com/gfx-rs/wgpu/issues/10990) is needed.
- **Move-along action:** wait for [#10409](https://github.com/gfx-rs/wgpu/issues/10409). Tell the author how this PR relates to [#10990](https://github.com/gfx-rs/wgpu/issues/10990).
- **Depth:** status only.

#### [#11051](https://github.com/gfx-rs/wgpu/issues/11051): Apply multiview load and store operations only to masked layers ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort high; importance high; Wgpu-core marks unmasked layers as initialized, so safe API can read uninitialized memory, and the DX12 part needs hardware tests.
- **Waiting on:** the maintainer. The PR conflicts with trunk. The DX12 change has only been compile-checked.
- **Last activity:** 2026-11-21, cwfitzgerald, push (2 commits).
- **Approvals:** none.
- **CI:** green on 66 checks (run before the conflicts).
- **Summary:** Makes one rule for multiview: load, store and resolve apply only to the layers in `multiview_mask`, and the other layers keep their contents. wgpu-core now tracks initialization and discard for each masked layer. DX12 clears only the masked layers through a temporary single-layer view. It fixes [#9620](https://github.com/gfx-rs/wgpu/issues/9620) and removes the `draw_multiview_noncontiguous` entry from [#9184](https://github.com/gfx-rs/wgpu/issues/9184). 9 files, about 570 changed lines, new tests and a CHANGELOG entry. Agent disclosure: Opus wrote it, Fable coordinated and wrote the description; both agent boxes are checked. [#10804](https://github.com/gfx-rs/wgpu/issues/10804) has a similar change (the same files in wgpu-core, DX12 and the docs).
- **To land:** rebase, run the DX12 tests on hardware (WARP in CI is the only DX12 run), and decide with [#10804](https://github.com/gfx-rs/wgpu/issues/10804) which PR keeps the change.
- **Move-along action:** rebase, undraft, and tell the author of [#10804](https://github.com/gfx-rs/wgpu/issues/10804) which PR has the layer tracking.
- **Depth:** status only.

#### [#11052](https://github.com/gfx-rs/wgpu/issues/11052): Keep indirect validation flags out of the offset words ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort medium; importance normal; It removes 19 expected failures on M5-class Apple GPUs that use KosmicKrisp, a small audience, but it changes the indirect draw validation shader of wgpu-core.
- **Waiting on:** the maintainer. The final form of the change has not run on an M5 GPU yet.
- **Last activity:** 2026-11-21, cwfitzgerald, opened.
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** Works around a Metal shader compiler bug on M5 GPUs (KosmicKrisp). In the indirect draw validation shader, flag bits in the offset words are widened before a shift, so the first word of each draw gets a count of 0. The PR moves the three flags into their own `flags` field in `MetadataEntry`. The entry grows from 16 to 20 bytes, and the metadata buffer is larger. It removes the 19 test expectations and adds a unit test for the buffer size. 6 files, about 190 changed lines. It follows [#10869](https://github.com/gfx-rs/wgpu/issues/10869) and relates to [#9187](https://github.com/gfx-rs/wgpu/issues/9187). Both agent boxes are checked (Opus and Fable).
- **To land:** run the tests on an M5 GPU, test DX12 and GL (not tested locally), and review the validation shader change.
- **Move-along action:** run it on the M5 machine, then undraft.
- **Depth:** status only.

#### [#11053](https://github.com/gfx-rs/wgpu/issues/11053): Update macOS test expectations for macOS 27 and MoltenVK 1.4.2 ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort low; importance low; It only changes test expectations and test harness code.
- **Waiting on:** the maintainer, to undraft.
- **Last activity:** 2026-11-21, cwfitzgerald, push (3 commits).
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Updates the macOS test expectations for macOS 27 and MoltenVK 1.4.2. `FailureCase` can match driver and macOS version ranges. The subgroup test fails only before macOS 27. A MoltenVK 1.4.2 padding bug in `struct_layout` has an expectation for three sub-tests. The surface test accepts `Suboptimal`. 9 files, about 180 changed lines. It relates to [#9184](https://github.com/gfx-rs/wgpu/issues/9184), [#10019](https://github.com/gfx-rs/wgpu/issues/10019) and [#10869](https://github.com/gfx-rs/wgpu/issues/10869). Both agent boxes are checked (Opus and Fable).
- **To land:** one review of the test code. No CHANGELOG entry is needed.
- **Move-along action:** undraft and merge after one review.
- **Depth:** status only.

#### [#11054](https://github.com/gfx-rs/wgpu/issues/11054): test(naga): move WGSL parse error tests to snapshot files ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort medium; importance low; A test-only change that the author marks as a proposal, and it needs a decision on the test method.
- **Waiting on:** author. The author is not sure the PR should merge.
- **Last activity:** 2026-11-21, stefnotch (contributor), comment: suggests `expect-test` for inline snapshots.
- **Approvals:** none.
- **CI:** green on 65 checks (run before the conflicts).
- **Summary:** Moves many WGSL error-message tests of naga to snapshot files, with input files in `naga/tests/in/wgsl-errors/`, and updates `docs/testing.md`. It closes [#11050](https://github.com/gfx-rs/wgpu/issues/11050). 100+ files, about 420 changed lines. The description says the code is LLM written, the idea is the author's and the author will review every move before undrafting.
- **To land:** rebase and decide if snapshots (the naga snapshot tool) or `expect-test` is the method. Then one review.
- **Move-along action:** tell the author if you want this direction.
- **Depth:** status only.

#### [#11055](https://github.com/gfx-rs/wgpu/issues/11055): Naga reflection ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort high; importance low; It adds a new public reflection API and moves types between crates, with no fix for users.
- **Waiting on:** author, to undraft. [#9843](https://github.com/gfx-rs/wgpu/issues/9843) needs this PR.
- **Last activity:** 2026-11-21, inner-daemons, opened (4 commits).
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** Moves shared IR types into `naga-types`. Adds `naga::reflect` for the interface of a module, and makes wgpu-core build its validation `Interface` from it. It is needed for [#9843](https://github.com/gfx-rs/wgpu/issues/9843). 37 files, about 3370 changed lines, and CHANGELOG entries. The description says an LLM wrote the code and the author read every line. The self-review box is not checked.
- **To land:** the author must undraft. Then a full review of the new API and of the wgpu-core change. A maintainer must decide on the new public naga API.
- **Move-along action:** nothing until the author undrafts.
- **Depth:** status only.

#### [#11056](https://github.com/gfx-rs/wgpu/issues/11056): Experimental AI slop uniformity analysis ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI red (2 failed); last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort high; importance low; The author says it is not meant to be undrafted or merged soon.
- **Waiting on:** author. The description says "NOT MEANT TO BE UNDRAFTED OR MERGED ANYTIME SOON".
- **Last activity:** 2026-11-21, inner-daemons, opened.
- **Approvals:** none.
- **CI:** the Validate job fails because naga-cli reports `Function [0] 'function_' is invalid` on bulk validation of snapshot output. The new analysis rejects a shader that the old analysis accepted. The Linux test job fails too (cause not read). The PR causes both.
- **Summary:** Implements the WGSL uniformity analysis in naga (new `valid/uniformity` module). It closes [#4369](https://github.com/gfx-rs/wgpu/issues/4369). 18 files, about 2270 changed lines. The author builds a mesh-shader experiment on it. The description names open problems: [#4317](https://github.com/gfx-rs/wgpu/issues/4317), and SPIR-V shaders that naga cannot prove correct.
- **To land:** not meant to land now.
- **Move-along action:** nothing.
- **Depth:** status only.

#### [#11058](https://github.com/gfx-rs/wgpu/issues/11058): [naga hlsl] Store whole matCx2 struct members in place ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-21.
- **Verdict:** Status note
- **Release:** effort medium; importance normal; It fixes an HLSL backend miscompile (a store to a `matCx2` struct member has no effect), a real bug with a limited audience.
- **Waiting on:** author, to undraft. The description says it was reviewed before it left draft, but the PR is still draft.
- **Last activity:** 2026-11-21, inner-daemons, opened.
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** The `SetMat` helper took the struct by value, so the store did nothing. The PR assigns the columns directly. This also avoids a copy of the struct that could race in workgroup memory. It closes [#10658](https://github.com/gfx-rs/wgpu/issues/10658), and credits the first fix in [#10678](https://github.com/gfx-rs/wgpu/issues/10678). 17 files (mostly snapshots), about 1300 changed lines, a regression test and a CHANGELOG entry. The description says an LLM found the issue and wrote the patch. [#11046](https://github.com/gfx-rs/wgpu/issues/11046) and [#11074](https://github.com/gfx-rs/wgpu/issues/11074) contain its commit.
- **To land:** the author undrafts. One review of the HLSL writer change.
- **Move-along action:** ask the author to undraft. This is the smallest fix of the naga stack that can land alone.
- **Depth:** status only.

#### [#11070](https://github.com/gfx-rs/wgpu/issues/11070): Naga uniform matrix layout pass ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-23.
- **Verdict:** Status note
- **Release:** effort high; importance low; It is a new pass on top of [#10409](https://github.com/gfx-rs/wgpu/issues/10409) with a 13000-line diff, and it has no description.
- **Waiting on:** author. [#10409](https://github.com/gfx-rs/wgpu/issues/10409) must land first. The PR conflicts with trunk.
- **Last activity:** 2026-11-23, inner-daemons, push.
- **Approvals:** none.
- **CI:** green on 66 checks (run before the conflicts).
- **Summary:** Adds a naga pass that changes the layout of uniform matrices (the `matCx2` problem), regression tests for matCx2 layout, and stores f16 immediates as 32-bit words for SPIR-V. The PR holds the 14 commits of [#10409](https://github.com/gfx-rs/wgpu/issues/10409) and 3 own commits (17 commits). The description is the empty template, except "Depends on [#10409](https://github.com/gfx-rs/wgpu/issues/10409)".
- **To land:** [#10409](https://github.com/gfx-rs/wgpu/issues/10409) must land first. The author must write the description and undraft, and must rebase.
- **Move-along action:** nothing now.
- **Depth:** status only.

#### [#11074](https://github.com/gfx-rs/wgpu/issues/11074): Naga passes combined ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-24.
- **Verdict:** Status note
- **Release:** effort high; importance low; The author says it is not meant to merge, and it is the place where all pass experiments meet.
- **Waiting on:** nobody. It is an integration branch.
- **Last activity:** 2026-11-24, inner-daemons, push.
- **Approvals:** none.
- **CI:** only 3 checks have a result (1 success, 2 neutral); CI did not run fully. The PR conflicts with trunk.
- **Summary:** Combines the naga pass PRs: the pass infrastructure, the zero init pass, the inliner, the matrix layout pass and a new loop bounding pass, plus a WGSL backend change and a HAL change for pipeline overrides. About 50 commits and 15000 changed lines. The description says it depends on all other pass PRs and is not meant to ever merge.
- **To land:** not meant to land.
- **Move-along action:** nothing. Close it when the separate PRs have landed.
- **Depth:** status only.

#### [#11079](https://github.com/gfx-rs/wgpu/issues/11079): Make GLSL reflection independent of naga module handles ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-23.
- **Verdict:** Status note
- **Release:** effort medium; importance low; A prerequisite refactor for [#10409](https://github.com/gfx-rs/wgpu/issues/10409) with no user-visible fix.
- **Waiting on:** author, to undraft. [#11045](https://github.com/gfx-rs/wgpu/issues/11045) must land first (the first commit is the [#11045](https://github.com/gfx-rs/wgpu/issues/11045) change).
- **Last activity:** 2026-11-23, inner-daemons, push.
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** The GLSL backend of naga returns reflection that refers to module handles. A pass can change these handles before the backend writes. The PR makes the reflection refer to bindings, and updates wgpu-hal GLES to use it. 12 files, about 460 changed lines, a CHANGELOG entry and a test file. The PR holds 3 commits, and [#10409](https://github.com/gfx-rs/wgpu/issues/10409) contains the same 3. The description says an LLM implemented it and the author reviewed every line.
- **To land:** [#11045](https://github.com/gfx-rs/wgpu/issues/11045) must land first. The author undrafts. One review of the naga GLSL and wgpu-hal GLES change.
- **Move-along action:** review [#11045](https://github.com/gfx-rs/wgpu/issues/11045) and this PR together. They unblock the pass stack.
- **Depth:** status only.

#### [#11089](https://github.com/gfx-rs/wgpu/issues/11089): Host copies write texture optimization ([@inner-daemons](https://github.com/inner-daemons)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI red (2 failed); last update 2026-11-24.
- **Verdict:** Status note
- **Release:** effort high; importance low; An optimization on top of [#9053](https://github.com/gfx-rs/wgpu/issues/9053), and the author says it affects Firefox and will not merge soon.
- **Waiting on:** author. [#9053](https://github.com/gfx-rs/wgpu/issues/9053) must land first. The PR conflicts with trunk and has failing tests.
- **Last activity:** 2026-11-24, inner-daemons, push (5 commits).
- **Approvals:** none.
- **CI:** the new test `host_texture_copy::host_texture_write_texture_compressed_ordering` panics at `tests/tests/wgpu-gpu/host_texture_copy.rs:1419` on GL, in the Linux and WebAssembly jobs. The `..._no_implicit_host_copy` variant fails on WebAssembly too. The PR causes this.
- **Summary:** Makes `Queue::write_texture` use host texture copies when the adapter supports them, which is faster on integrated GPUs. It also reports `HOST_COPY_OPTIMAL` for compressed formats on Metal and only when true for all formats on Vulkan. The PR holds the 4 commits of [#9053](https://github.com/gfx-rs/wgpu/issues/9053) and 1 own commit. 100+ files, about 1880 changed lines. The description says it is security relevant for Firefox and not expected to merge soon.
- **To land:** [#9053](https://github.com/gfx-rs/wgpu/issues/9053) must land first. Then the author must fix the test failures and rebase. A full review by wgpu-core maintainers is needed.
- **Move-along action:** nothing until [#9053](https://github.com/gfx-rs/wgpu/issues/9053) moves.
- **Depth:** status only.

#### [#11106](https://github.com/gfx-rs/wgpu/issues/11106): Use drop impl'd hal wrappers to prevent resource leaks. ([@Vecvec](https://github.com/Vecvec)) [draft]
- **State (2026-11-30):** draft; mergeable; CI green; last update 2026-11-26.
- **Verdict:** Status note
- **Release:** effort high; importance low; A proof of concept for a leak fix, and the author asks that nobody merges it yet.
- **Waiting on:** author. The author wants a decision on whether the idea is worth continuing.
- **Last activity:** 2026-11-26, Vecvec, push. 2026-11-24, Vecvec (member), comment: a library for part of the work exists but is unused in most places.
- **Approvals:** none.
- **CI:** green on 65 checks.
- **Summary:** Adds raw resource wrappers in wgpu-core that borrow the device and destroy the resource on drop. This should prevent the leaks of [#10159](https://github.com/gfx-rs/wgpu/issues/10159) and later leaks. Buffers, the indirect validation bind groups, the timestamp normalizer and the command buffer of `pre_submit` use it. 8 files, about 300 changed lines. The testing section says "None". The description says "Proof of concept please don't merge yet".
- **To land:** a maintainer must say if the design is right. Then the author must convert all resource types and add tests.
- **Move-along action:** reply on the design (drop-based wrappers in wgpu-core). Do not review code yet.
- **Depth:** status only.

#### [#11109](https://github.com/gfx-rs/wgpu/issues/11109): Switch CI to Blacksmith runners ([@cwfitzgerald](https://github.com/cwfitzgerald)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-25.
- **Verdict:** Status note
- **Release:** effort medium; importance low; It changes the CI runner provider, with no change to wgpu itself, and it has open points about forks and the runner size.
- **Waiting on:** the maintainer. The PR is not ready: it has a commit "DEBUG: cache-hot test (do not merge)", and it must make the runner choice conditional (see the review of nazar-pc).
- **Last activity:** 2026-11-25, cwfitzgerald, review comment: "Oh yes, good point!" on the suggestion of nazar-pc (contributor) to select the Blacksmith runners only when the repository owner is `gfx-rs`, so that forks can run CI on GitHub runners.
- **Approvals:** none.
- **CI:** the head is the DEBUG commit and only a small part of the matrix ran. There are no failures in that part.
- **Summary:** Moves every CI job from GitHub-hosted runners to Blacksmith runners (2 vCPU Linux, 2 vCPU Windows, 6 vCPU macOS). The aarch64 Linux clippy job builds natively on an ARM runner. It also holds the commit "Read D3D12 Agility SDK options from the environment in deno_webgpu and multi_instance test". 13 files, about 2180 changed lines. The description says nothing ran on Blacksmith before this PR and lists risks (the GitHub App, fork runs, timeouts, the Windows watchdog, ARM64 MSVC tools). Both agent boxes are checked (Fable, Sonnet, Opus).
- **Check of the merge state:** the PR is open and draft. It is not merged, and trunk does not hold this change. A GitHub API compare shows the PR head is 3 commits ahead of and 14 commits behind trunk, so the PR has conflicts. The newest 5 commits of trunk are naga, core and Renovate changes. The commit "Switch CI to Blacksmith runners" that you see in the local checkout comes from a local branch (`cf/blacksmith-ci-real`) with other hashes (the PR commit is `e13691f0b`). It is not on trunk.
- **To land:** remove the DEBUG commit, make the runner choice conditional on the owner, rebase, and check the full matrix on Blacksmith (Windows watchdog, ARM64 tools, timeouts). Move the Agility SDK commit into its own PR if it must land separately.
- **Move-along action:** decide if you want the Blacksmith move. If yes, do the conditional runner change and a full run.
- **Depth:** status only.

#### [#11173](https://github.com/gfx-rs/wgpu/issues/11173): [naga spv, wgpu-hal] Emit implicit-layout types for Workgroup/TaskPayload/Private/Function, support OpCopyLogical in spv-in, and re-enable VUID-StandaloneSpirv-None-10684 ([@a1x-an](https://github.com/a1x-an)) [draft]
- **State (2026-11-30):** draft; has conflicts; CI green; last update 2026-11-29.
- **Verdict:** Status note
- **Release:** effort high; importance normal; It fixes Vulkan validation and driver bugs on Adreno and Mali for some shaders, but it is a very large change with no design discussion.
- **Waiting on:** a maintainer decision on the design. The author says a PR of this size normally follows an RFC and offers to split it. The PR conflicts with trunk.
- **Last activity:** 2026-11-30, a1x-an, push (2 commits).
- **Approvals:** none.
- **CI:** green on 66 checks.
- **Summary:** Makes the SPIR-V backend of naga write implicit-layout types for `Workgroup`, `TaskPayload`, `Private` and `Function` storage, and re-enables the validation message VUID-StandaloneSpirv-None-10684 in wgpu-hal. The SPIR-V frontend gets `OpCopyLogical`, null initializers for workgroup variables and metadata that survives type deduplication. It has workarounds for Qualcomm Adreno and ARM Mali drivers and for mesh-shader task payloads. 46 files, about 14000 changed lines in total (the author says 2806 added and 234 removed lines are production code; the rest is tests and snapshots). The description says an LLM helped with the code, the tests and the text. The agent-disclosure boxes are removed from the template.
- **To land:** a naga maintainer must say if the design is acceptable, and the author must split the PR into small PRs (the author offers this) and rebase. A full review of spv-out and spv-in is needed.
- **Move-along action:** reply to the author: ask for a design issue first and for a split. Check the LLM-use policy of the repository, because the template boxes are missing.
- **Depth:** status only.

## Issues

#### [#8354](https://github.com/gfx-rs/wgpu/issues/8354): Implement DXGI swapchain for Vulkan ([@cwfitzgerald](https://github.com/cwfitzgerald)) [issue]
- **Status:** Tracking issue. Plan: land the swapchain interface refactor ([#8356](https://github.com/gfx-rs/wgpu/issues/8356)) and the DXGI backend ([#8388](https://github.com/gfx-rs/wgpu/issues/8388)), get testers, make it default early in a release cycle. [#8356](https://github.com/gfx-rs/wgpu/issues/8356) is closed (2025-10-27; merge status unverified). [#8388](https://github.com/gfx-rs/wgpu/issues/8388) is still open, last updated 2026-10-07, assigned to inner-daemons and andyleiserson. The later checklist items are not started. Comments: your maintainer-meeting summary (2025-10-22), a question about the "shader story" (answered by a non-maintainer, linking [#7443](https://github.com/gfx-rs/wgpu/issues/7443) and [#4155](https://github.com/gfx-rs/wgpu/issues/4155)), no activity from the team since.
- **Waiting on:** other reviewers (inner-daemons, andyleiserson on [#8388](https://github.com/gfx-rs/wgpu/issues/8388))
- **Recommended action:** Act: keep open. Tick the [#8356](https://github.com/gfx-rs/wgpu/issues/8356) checkbox, since that PR is closed. Then push [#8388](https://github.com/gfx-rs/wgpu/issues/8388) through review; the issue is the tracker for the rollout plan. Do not close.
- **Notes:**
  - The checklist boxes are still empty even though [#8356](https://github.com/gfx-rs/wgpu/issues/8356) is closed. Confirm it was merged and not just closed (the closing data does not show a merging PR, `closed_by_pull_requests` is empty).
  - The issue is 13 months old. If the "turn on by default early in the cycle" plan still holds, [#8388](https://github.com/gfx-rs/wgpu/issues/8388) must land soon to fit the next release.
  - The explanation of the "shader story" asked by Imberflur is still answered only by a community member; consider confirming it or editing the body.

#### [#9125](https://github.com/gfx-rs/wgpu/issues/9125): Increase GitHub Actions concurrent job limits 20->60 ([@inner-daemons](https://github.com/inner-daemons)) [issue]
- **Status:** You contacted GitHub support. On 2026-09-17 you reported the limit went from 20 to 40; the next step GitHub offers is a team plan, which you said is too expensive for how the repo is managed, and you will discuss alternatives. Andy suggested also asking for more cache storage, because PR caches evict trunk caches. No later update, and no linked PR.
- **Waiting on:** maintainer (you), then GitHub support
- **Recommended action:** Reply with a position: post the outcome of the talk with GitHub, retitle to "20->40 done, 60 pending", and either keep it open for the 60 limit and the cache request or close it as partly resolved. Suggest closing if no further increase is expected.
- **Notes:**
  - The cache storage request from Andy was not mentioned in your 09-17 reply. Ask GitHub about it in the same conversation.
  - CI on [#9053](https://github.com/gfx-rs/wgpu/issues/9053) and [#8653](https://github.com/gfx-rs/wgpu/issues/8653) ran roughly 20-25 minutes end to end on Aug 25, before the 09-17 increase, so there is no data yet on the effect.
  - Alternatives to a paid plan (fewer matrix jobs, merge queue only for heavy jobs) are not yet discussed in the issue.

#### [#10622](https://github.com/gfx-rs/wgpu/issues/10622): Encourage giving rationales for PRs ([@kpreid](https://github.com/kpreid)) [issue]
- **Status:** kpreid proposes renaming the "Connections" section of the PR template to "Context" and telling authors to give a use case or other justification when there is no issue to link. You and kpreid are assigned. One comment (Vipitis) supports the change, adds an example CONTRIBUTING, and asks for a link to the "designing new features" section of `CONTRIBUTING.md` in the template. No PR yet. The template in the local trunk checkout still says "Connections".
- **Waiting on:** maintainer (you) to confirm the direction, or kpreid to open the PR
- **Recommended action:** Act: reply with a position "yes, send the PR" and ask kpreid to include the `CONTRIBUTING.md` link. It is a small template-only change and one-line agreement unblocks it.
- **Notes:**
  - Fits your own rule that PRs need a description with motivation (you asked for one on [#9053](https://github.com/gfx-rs/wgpu/issues/9053)).
  - Label `firefox: triaged` is already set, so no triage step remains.
  - Keep the checkbox section in sync if the template is reworded.
