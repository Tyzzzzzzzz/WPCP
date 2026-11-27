# WPCP Checkpoints

These are the WPCP checkpoints of the submitted version. They were trained with the stats token computed
from the binned tokens, before the raw-depth fix, and the HGSVC3 ones on the submitted HGSVC3 arrays.
The current code feeds the stats token from the raw read depth, so these checkpoints still load and run
but are not matched to the current inputs. The revision retrains these models (see the README, section 8).

```text
nopretrained/chaisson/no-pretrain_postchunk1000_3x30y20ep.pt
nopretrained/hgsvc3/no-pretrain_postchunk1000_3x30y20ep.pt
clip_pretrained/chaisson/clipped_postchunk1000_3x30y20ep.pt
clip_pretrained/hgsvc3/clipped_postchunk1000_3x30y20ep.pt
```
