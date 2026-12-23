webgpu: true if the change can alter what a WebGPU implementation built on wgpu (Firefox, Deno,
Servo) does at run time, its speed or memory use, or a Rust API that it calls. False if it cannot.
That is code that no WebGPU implementation compiles or reaches, such as a native-only feature, the
native-only extras of a back end, examples or native-only tooling. It is also shared code that runs
only for input that cannot come from WebGPU, such as a float that is not finite, which WebIDL
refuses. It is also a change with no effect at run time in shared code: lint attributes, comments,
docs, formatting, tests, CI, lock files and renames, also of a public item that an implementation
must then rename in its own code. A change of only the text of an error is no effect, unless the PR
is about the error text that WebGPU shows.
The rule for doubt above does not apply: if the change has an effect at run time and you cannot tell
if an implementation reaches it, true. This is not the label `backend: webgpu`: that label is the
wgpu back end that runs on top of the WebGPU of a browser, and a change to only that back end affects
no WebGPU implementation. The section "Classification labels" shows the label that each value sets.
Give your own value, confidence and reason as for type.
