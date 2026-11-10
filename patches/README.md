# Upstream patches

Changes to `third_party/MAPF-GPT` are kept here as patch files, never committed inside the submodule.
Each patch must be approved by the team first.

Apply all patches:

```bash
for p in patches/*.patch; do git -C third_party/MAPF-GPT apply "../../$p"; done
```

Create a patch after editing the submodule:

```bash
git -C third_party/MAPF-GPT diff > patches/NNNN-short-name.patch
```

No patches yet.
