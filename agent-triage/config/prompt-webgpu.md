webgpu: true if a WebGPU implementation built on wgpu (Firefox, Deno, Servo) can observe the
change in any way. False if the change touches only code that no WebGPU implementation compiles or
reaches, such as a native-only feature, the native-only extras of a back end, examples or
native-only tooling. The rule for doubt above does not apply. When in doubt, true. This is not the
label `backend: webgpu`: that label is the wgpu back end that runs on top of the WebGPU of a
browser, and a change to only that back end affects no WebGPU implementation. The section
"Classification labels" shows the label that each value sets. Give your own value, confidence and
reason as for type.
