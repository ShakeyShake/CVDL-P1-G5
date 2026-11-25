# Orientation runtime assets

The package retains the frozen ResNet18 backbone and orientation reference
vectors used by the existing automatic route. The acceptance flag remains false.
These assets do not constitute a reliable orientation model or a stage model.

`orientation/models/automatic_orientation/pretrained/source.json` records the
upstream checkpoint URL, documentation and digest. The backbone bytes and
reference-vector bytes were copied without modification. No new third-party
licence was assigned by this packaging task.

The model's `reference_provenance.json` contains only source dataset, source
hash, duplicate group, person ID and batch ID, in the same sorted reference
order used by the original checker. The list and checkpoint/vector files are
hash-checked by the runtime. Its config differs only to select this standalone
provenance representation and to describe the packaged scope.

The original review JSON, saved query rotation decisions, original photographs,
diagnostic figures and historical experiments are not included. Known query
source/identity/duplicate/hash exclusions still apply. Missing identity evidence
still limits exclusions for unknown inputs. Displaying an image does not train
or enable this checker.
