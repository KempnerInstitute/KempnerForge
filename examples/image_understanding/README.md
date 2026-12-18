# Image-understanding example

The image-understanding recipe on the core `Transformer`: a **Joint-Decoder**
VLM with a **SigLIP2** image encoder (`google/siglip2-so400m-patch16-512`), an
**avgpool** connector and a **Qwen3-0.6B** backbone, trained in two stages
(captioning on a frozen backbone, then an instruction mixture with everything
training). Everything here is entry points and their tests; `kempnerforge/`
never imports it, so this directory can be deleted without touching the core.

## Layout

```
examples/image_understanding/
├── README.md
├── train.py              # training entry point
├── evaluate_checkpoint.py   # evaluation entry point (below)
├── mixture.py            # packed loader over a mixture of image-text sources
├── configs/
│   ├── eval_tasks.toml   # the board's evaluation tasks, RealWorldQA and MathVista, with placeholder paths
│   ├── evaluate_checkpoint.sbatch   # sample job script for evaluating one checkpoint
│   ├── qwen3_0.6b_siglip2_p16_512_stage1.toml          # stage 1 on DataComp captions
│   └── qwen3_0.6b_siglip2_p16_512_tile3x3_stage2.toml  # stage 2 on the packed mixture
├── mixtures/
│   ├── stage1_datacomp.toml                       # stage 1's source, with a placeholder path
│   └── stage2_testbed_finevision_pixmo_text.toml  # stage 2's sources, with placeholder paths
├── evaluation/           # checkpoint evaluator, periodic evaluation, tasks and scorers (below)
├── image_text/           # image-text dataset readers and chat renderer (below)
├── scripts/
│   ├── convert_finevision_to_arrow.py  # FineVision parquet -> memory-mappable Arrow
│   ├── convert_pt_checkpoint.py        # a .pt joint-decoder checkpoint -> DCP
│   ├── train_stage.sh                  # SLURM job script for either stage (below)
│   └── submit_eval.sh                  # --eval-command that train_stage.sh passes
└── tests/
    ├── test_image_understanding_entry.py   # the entry point loads a config and hands it off
    ├── test_convert_pt_checkpoint.py       # the .pt checkpoint converter
    ├── test_stage_presets.py               # the stage presets load with their precision settings
    ├── test_launch_scripts.py              # the SLURM scripts above, with stub srun and sbatch
    ├── evaluation/       # evaluator, periodic evaluation, task-file and scorer tests (CPU)
    └── image_text/       # reader and renderer tests (CPU)
```

## Run it

The entry point takes a TOML config and the usual `--section.key=value`
overrides:

```bash
uv run torchrun --nproc_per_node=4 examples/image_understanding/train.py \
    <config.toml> --train.grad_accum_steps=4 \
    --checkpoint.load_path=/your/init/checkpoint --checkpoint.dir=/your/run/dir
```

`--mixture=<mixture.toml>` trains on a packed mixture of the image-text readers
below instead of the `[data]` source; see [Stage 1 on DataComp
captions](#stage-1-on-datacomp-captions) and [Stage 2 on the packed
mixture](#stage-2-on-the-packed-mixture) for the presets here. For other
runs, write a config the way the [VLM example](../vlm/README.md) does,
with `vlm.arch = "joint_decoder"`, `vision_encoder.type = "siglip2"` and
`adapter.type = "avgpool"`. The geometry is the recipe's: a 512 px view is
32 × 32 = 1024 patch tokens, pooled 2 × 2 to 256 visual tokens, plus
`max_text_len = 256` text tokens, so `max_seq_len = 512`.

A mixture file lists its sources as `[[source]]` tables, each a reader and its
options, and puts the `ChatRenderer` options the run does not set in
`[render]`, which must set `answer_only` (`true` trains only the assistant
replies, `false` every text token); `[packing]` may set `view_groups`. The file
is checked before training starts, so an unknown option, or a missing one such
as `answer_only`, stops the run before the model is built.

## Image-text datasets

`image_text/` reads the recipe's image-text sources and renders them into the
samples `VLMCollator` batches.

- `testbed.py`: COCO Karpathy captions, VQAv2 (LAVIS layout), TextVQA, DocVQA and
  ChartQA (human and augmented); a row whose image does not decode is passed over.
- `render.py`: `ChatRenderer` applies the tokenizer's chat template (prompt then
  answer for single-turn rows, the full template for conversations) and trains only
  the assistant replies when `answer_only` (with `train_reply_prefix`, also what
  the template writes between the assistant header and a reply, such as an empty
  think block, for each reply the text budget keeps part of); `max_images` caps
  how many images a document may bring (no cap by default).
  `RenderedDataset` draws one reference
  answer per turn from a seed and the row index, so a resume draws the same answers,
  and passes over a document the renderer refuses (replies that are all empty, or
  that the text budget cuts away), up to `max_attempts` in a row; `skipped` counts them with
  the reader's skips, per rank, and loader workers forked from the training
  process add to its count.
- `pixmo.py`: PixMo captions, CapQA, pointing, counting and point-explanations;
  `points.py` writes the point answers.
- `finevision.py`: FineVision subsets from their memory-mappable Arrow copy.
- `datacomp.py`: DataComp-1B captions, streamed from its webdataset tar shards with
  no index or conversion step (`DataCompStream`); `RenderedStream` renders a
  stream the way `RenderedDataset` renders a reader, and `stream.py`'s
  `StreamLoader` loads it so that a resume continues where training stopped.
- `packing.py`: `PackedLoader` packs a dataset's rendered documents into one row of
  `seq_len` per batch, for packed training.

The renderer resizes each image square to `image_size`, or with `tile_grid` cuts
it into views as `vlm.tile_grid` does. A sample has the core dataset's shapes, so
`VLMCollator` and `PackedVLMCollator` batch it: every image of a document
concatenated by default (`max_images=None`), at most `max_images` of them, a
single image with `max_images=1`, or none for a text-only document, and
`text_len` counts its real tokens. A document with more images than
`max_images` is passed over, and `RenderedDataset` refuses a reader that keeps
rows with more images than its renderer takes. `max_text_len=None` keeps the whole text
unpadded, for packing. PixMo-Count stores its points in pixels; they are
converted to percent of the image, the unit the other PixMo sources use. A
counting answer lists its points before the count, so a row with many points
outruns `max_text_len` and trains only the leading points. `max_points` retains
the count only when the cap is small enough for the label and the text budget:
with a 40-point `dot` row at 256 tokens, a cap of 30 still cuts the count, while
a cap of 3 keeps it.

`FineVisionArrow` keeps the rows with from `min_images` (0) to `max_images` (no
cap) images, using the per-row image counts `index.npz` stores; an index written
without them takes the counts from `num_images`. The defaults read every image of
a row, and the rows without images as text-only documents, so a `text_*` subset
reads as is; `min_images=1` leaves out the text-only rows, and `text_only` keeps
only them without reading the image column. Only an entry with image bytes counts
as an image, so a blank entry, `{"bytes": None, "path": None}`, or a null one is
neither counted nor read, and a row whose only entries are blank reads as a
text-only document; for a subset converted before that, `index --recount-images`
counts each file's images again from its Arrow file. A row is kept when its
conversation holds a turn and the last turn has a reply; every turn is read, a
missing user message or reply as empty text. `index` recomputes the keep flags of
a file converted under an earlier keep rule, so a copy converted before needs only
`index` run again.

Convert FineVision once; any number of `convert` processes can share the work,
a file that fails to convert is listed at the end without stopping the others,
and `index` refuses a subset with a file missing or whose parquet file changed
size since its conversion:

```bash
uv run python examples/image_understanding/scripts/convert_finevision_to_arrow.py convert \
    --src path-to-FineVision --dst path-to-FineVision-arrow --procs 8
uv run python examples/image_understanding/scripts/convert_finevision_to_arrow.py index \
    --src path-to-FineVision --dst path-to-FineVision-arrow
```

### Packing documents

`PackedLoader` reads a dataset, such as a `ConcatDataset` of `RenderedDataset`s
over several sources (a source listed twice counts twice), in an order shuffled
each pass and split evenly across data-parallel ranks. It packs the documents in
that order into one row of `seq_len` per batch: a row takes documents until the
next one would overflow it, and that document opens the next row. A document
whose images' tokens and text together exceed `seq_len` is passed over and
counted in `oversize`. Text-only documents pack beside image documents. With
`view_groups=True` each batch carries `attention_group_ids` that let the tokens of
each image view attend to each other in both directions, while attention stays
causal across views and text and never crosses documents. Passes
follow one another without end, and `state_dict` records where the next row
starts, so a resume packs the same rows. Each pass seeds its loader workers from
its own generator, so iterating leaves the global random state alone, and
`in_order=False` is refused. The workers ignore SIGTERM, so outside the training
loop, whose `BatchStream.close` shuts them down, call `close()` in a `finally`
block: an open loader with workers blocks the interpreter at exit. Render for it with `max_text_len=None`
and `max_images=None`, so documents are neither cut nor capped and `seq_len`
alone bounds them.

DataComp has no index, so its reader streams: the shards are listed once,
reordered every epoch from the seed, and dealt out to data-parallel ranks and
then to loader workers, without end. Each worker keeps `open_shards` of its
shards open (4 by default) and takes every sample from one of them drawn at
random, so a batch mixes several shards; each shard is still read front to back,
with no buffer of samples to hold. A sample without a decodable image or a
caption is passed over, as is the rest of a shard that stops being a readable
tar, and a shard with no samples counts as one skip. `StreamLoader` records the
position of every batch it hands out, so the stream's `state_dict` holds where
training stopped, and a resume continues from the next sample with batches in
the order they would have come, whichever way the loader workers are started. A
resume must use the same seed, ranks, workers, `open_shards` and shard list.
Pass the stream's `num_workers` to the loader too:

```python
stream = DataCompStream(
    "/path/to/datacomp-1b/raw/webdataset",
    prompt="Describe the image briefly.",
    rank=dp_rank,
    world_size=dp_size,
    num_workers=4,
    seed=seed,
    open_shards=4,
)
rendered = RenderedStream(stream, renderer, seed=seed, rank=dp_rank)
loader = StreamLoader(rendered, batch_size=16, num_workers=4)
```

## Tile images

By default every image is one `hf_image_size` view. `vlm.tile_grid = n` encodes
it as `n × n` crops instead, each `hf_image_size` px, cut from the image resized
to `n × hf_image_size` square, preceded by the whole image at `hf_image_size`
unless `vlm.tile_global = false`:

```toml
[vlm]
arch = "joint_decoder"
max_text_len = 256
tile_grid = 3          # 9 crops in raster order
tile_global = true     # plus the whole image first: 10 views
```

The views travel like a clip's frames (`pixel_values` is `(B, views, 3, H, W)`),
so the sequence budget is `views × tokens per view + max_text_len`, and the
config and build checks enforce it. With this example's 256 tokens per view
and `max_text_len = 256`, the 10 views above need `model.max_seq_len` and
`train.seq_len` of at least 2816, so raise both from the presets' 512 before
turning tiling on. `tile_image` in `kempnerforge/data/vlm_dataset.py` is the
preprocessor at training and at evaluation, so an evaluation tiles exactly as
training did. The crops come from the image resized to a square canvas, so a
wide or tall image is stretched the way its single view already is; a grid
that follows the aspect ratio is not implemented. An image smaller than the
`n × hf_image_size` canvas is upsampled onto it, so its crops cost tokens
without adding detail; tiling pays off on sources larger than the canvas.
Tiling applies to the image path only; a `[video]` run rejects it.

## Pack documents

By default every row holds one document: its image tokens, then its text
right-padded to `vlm.max_text_len`. With `data.pack_sequences = true` on a
`joint_decoder` run, `PackedVLMCollator` packs the `train.batch_size` documents
of each micro-batch first-fit into rows of `train.seq_len` instead. Each
document is its image's token slots followed by its real text, `doc_ids` keeps
attention inside a document, and the wrapper writes each image's tokens over
its slots (`ModalityContext.inline_embeds`). Each document's positions
restart at 0, so a document sees the positions it would on the unpacked path,
and the LM head runs on the text positions only, so the loss and the head's
memory match the unpacked path too. The z-loss averages over those positions,
where the unpacked path's also averages over each row's text padding, so the
two differ slightly when `train.z_loss_weight > 0`. Packing does not run with
`train.compute_precision = "fp8"`.
The number of rows follows the documents' lengths, so it varies between
micro-batches.

```toml
[vision_encoder]
type = "siglip2"
path = "google/siglip2-so400m-patch16-512"

[adapter]
type = "avgpool"
pool_window = 2            # 256 tokens per image in the row

[vlm]
arch = "joint_decoder"
max_text_len = 256         # per-document text cap

[data]
pack_sequences = true
hf_image_size = 512        # the checkpoint's resolution: 32 × 32 patches

[model]
max_seq_len = 2048         # the RoPE table must cover a full row

[train]
seq_len = 2048             # row length; batch_size documents per micro-batch
```

`attention_backend = "flex"` makes the packed mask block-sparse. Under
`compile_model`, a micro-batch that packs into a single row compiles its own
graph (a size of 1 cannot be made dynamic), so size `train.batch_size` for at
least two rows. The views of
an image attend causally; bidirectional image attention is a follow-up on the
core's attention groups. A `[video]` run and the other arches do not pack.

## Mix in text-only documents

Image-text mixes often carry documents without an image, such as FineVision's
`text_*` subsets. A row whose image column is `None` or an empty list is a
text-only document; no setting turns this on. Without packing it
takes a blank image and a `frame_mask` entry of `False`, so its image tokens
are hidden from attention; the document still occupies the image positions,
so its text sits after them in the row and in the position encoding, as a
masked image document rather than plain text. With packing it is just its
text, and a micro-batch of nothing but text carries no images; the vision
encoder and adapter then run on one blank image whose output carries no weight,
so FSDP2's collectives still see every rank, and under `train.compile_model`
such a micro-batch is a second compiled graph. When the loaded dataset holds
text-only rows, every unpacked batch carries a `frame_mask`, so the prefix
route's attention takes an explicit dense mask rather than the unmasked causal
fast path (or the flex backend's block-sparse mask) for that run, and never
flips between the two. On `cross_attention` a text-only row skips the
cross-attention blocks: their attention and MLP updates are zeroed for that
row, so its text runs through the backbone alone. On `mot` the hidden blank
image's tokens still pass through the image experts. On `moma` they are dropped
before routing, so they take no expert capacity; a micro-batch with no image
gives the image experts zero gradients. On `joint_decoder` and `moma` the frame
mask reaches attention under `model.sdpa_backend`, whose `"flash"` kernel takes
no mask on CUDA, so on CUDA an unpacked dataset with text-only rows and
`data.hf_max_images = 1` is refused with `model.sdpa_backend = "flash"` under
either `attention_backend`, `"sdpa"` or `"flex"`; on CPU it is not.

## Documents with several images

An image column that holds a list of images is a multi-image document.
`data.hf_max_images = n` (`n >= 2`) accepts up to `n` of them per document, in
list order. A row with more than `n` images, at any cap including the
default of `1`, is skipped when the dataset is loaded, and one warning counts
the skipped rows. The images' tokens go before the document's text, each image
in its own block, which is the layout packing uses; with `vlm.tile_grid` set, each
image contributes all of its views in order. With `data.pack_sequences = true`
such documents pack like any other; without it the same packer lays each
document out in its own row of `train.seq_len`, so the token tensors keep one
shape across micro-batches and ranks (the image tensor still holds the batch's
image count). Both need `vlm.arch = "joint_decoder"` and not
`train.compute_precision = "fp8"`, nor `model.sdpa_backend = "flash"` under
`attention_backend = "sdpa"`; and `n` images' tokens (every view of each) plus `vlm.max_text_len` have to fit `train.seq_len` and
`model.max_seq_len`. The config checks that when `vision_encoder.num_tokens` is
set; the data pipeline checks it again against the built model's token count
before training starts, with packing or without, so a probed encoder is
covered too.

## Start from the pretrained backbone

Stage 1 warm-starts from a checkpoint that holds the pretrained Qwen3-0.6B
backbone and the pretrained SigLIP2 encoder, with a fresh connector. The
converter the VLM example ships builds it from your config, so the written
checkpoint matches the model exactly; with `tie_embeddings = false` it starts
the untied output head as a copy of the tied source's embedding:

```bash
uv run python examples/vlm/scripts/convert_hf_backbone.py \
    --hf-dir Qwen/Qwen3-0.6B \
    --config <config.toml> \
    --out /your/init/checkpoint
```

Then pass it as `--checkpoint.load_path` with
`checkpoint.exclude_from_loading = ["optimizer"]`, so the converted weights load
and the optimizer starts fresh. Stage 2 starts from a stage-1 checkpoint as
weights alone with `checkpoint.exclude_from_loading = ["optimizer", "train_state"]`,
so its step and schedule start again from 0.

## Stage 1 on DataComp captions

`configs/qwen3_0.6b_siglip2_p16_512_stage1.toml` trains the SigLIP2 so400m/16
encoder at 512 px and the connector on DataComp-1B captions, with Qwen3-0.6B
frozen. Each image is one 512 px view pooled 2 × 2 to 256 tokens, and the
encoder drops its unused attention-pooling head (`drop_pooling_head`). Rows are 12288
positions, one micro-batch per step, on 16 GPUs (`dp_replicate = 4` ×
`dp_shard = 4`), for 50,000 steps. The optimizer is AdamW (betas 0.9 and 0.999,
weight decay 0.01 on every parameter) at 2e-4 for the connector and 6e-6 for the
encoder, which runs in float32, with 5000 warmup steps from 5e-4 of it, then
cosine to a tenth; gradients are not clipped. The rest computes in bf16 over
float32 master weights (`fp32_master_weights`), with TF32 matmuls, the
cross-entropy in float32 (`fp32_cross_entropy`) and the gradients reduced in
bf16 (`train.grad_reduce_dtype`); AdamW runs its unfused kernel (`fused = false`). `mixtures/stage1_datacomp.toml`
streams the shards (replace `path-to-datacomp-1b` with the root holding
`raw/webdataset`), asks "Provide a short caption for the image." after a space,
and trains every text token of the conversation (`answer_only = false`). A
`datacomp` source streams, so it is a mixture's only source; the stream's
`state_dict` resumes at the first caption of the next row.

The run starts from the pretrained backbone, written for this config with a
fresh connector (see [Start from the pretrained backbone](#start-from-the-pretrained-backbone)):

```bash
uv run python examples/vlm/scripts/convert_hf_backbone.py \
    --hf-dir Qwen/Qwen3-0.6B \
    --config examples/image_understanding/configs/qwen3_0.6b_siglip2_p16_512_stage1.toml \
    --out /your/backbone/checkpoint
```

The run takes 4 nodes of 4 GPUs; `scripts/train_stage.sh` launches it (see
[Launch the stages on SLURM](#launch-the-stages-on-slurm)):

```bash
sbatch --job-name=iu-stage1 examples/image_understanding/scripts/train_stage.sh \
    stage1 /your/stage1/dir /your/backbone/checkpoint
```

## Stage 2 on the packed mixture

`configs/qwen3_0.6b_siglip2_p16_512_tile3x3_stage2.toml` trains every module of
Qwen3-0.6B with SigLIP2 so400m/16 at 512 px. Each image is cut into a 3 × 3 grid
of 512 px views after the whole image, and each view is pooled 2 × 2 to 256
tokens, so an image takes 2560 positions; the encoder drops its unused
attention-pooling head (`drop_pooling_head`). Rows are 16384 positions, two
micro-batches per step, on 16 GPUs (`dp_replicate = 4` × `dp_shard = 4`), which
is 524,288 positions a step for 90,000 steps. The optimizer is Muon with Nesterov
momentum, updates scaled to AdamW's RMS (`match_rms_adamw`) and orthogonalized
over whole matrices (`exact`), AdamW for the embeddings, the output head and the
other non-matrix parameters, weight decay 0.01 on every parameter, a learning
rate of 5e-5 for the backbone and 1e-5 for the encoder and the connector,
6000 warmup steps from 5e-4 of it, then cosine to a tenth. Gradients are not
clipped (`grad_clip_norm = inf`). Precision is stage 1's, with the encoder in
bf16 too and its gradients reduced in bf16 (`vision_encoder.grad_reduce_dtype`),
and Muon's Newton-Schulz iterations run in bf16 (`muon_ns_dtype`).

`mixtures/stage2_testbed_finevision_pixmo_text.toml` lists its sources: COCO
captions, VQAv2, ChartQA (human and augmented), DocVQA and TextVQA ten times
each, the PixMo sources with their own repeats, and every FineVision subset of
the Arrow copy once, the `text_*` ones included, less `a_okvqa` and `aokvqa`
(they overlap the A-OKVQA evaluation) and three long chain-of-thought text
subsets. Replace `path-to-testbed` with the root holding `annotations/` and
`vision/`, and `path-to-FineVision-arrow` with the converted copy. Replies are
trained with the empty think block before them (`train_reply_prefix`), each
prompt starts with a space (`lead_space`), and each view's tokens attend to each
other in both directions (`view_groups`).

The run starts from the last stage-1 checkpoint, `/your/stage1/dir/step_50000`,
as weights alone (the preset excludes `optimizer` and `train_state` from loading),
writing to a fresh `checkpoint.dir`; see the launch below. A stage-1 checkpoint
saved as one `.pt` state dict is written as a DCP for this config first: replace
`path-to-stage1-checkpoint.pt` with one of this preset's encoder (SigLIP2
so400m/16 at 512 px) and connector (2 × 2 pooling into the RMS-normed GELU MLP). The converter
reads either name of the connector's tensors (`adapter.norm` and
`adapter.proj.{0,2}`, or `adapter.model.ln_q` and `adapter.model.mlp.{0,2}`); a
checkpoint of another encoder, such as SigLIP so400m/14 at 224 px, is refused on
its shapes.

```bash
uv run python examples/image_understanding/scripts/convert_pt_checkpoint.py \
    --checkpoint path-to-stage1-checkpoint.pt \
    --config examples/image_understanding/configs/qwen3_0.6b_siglip2_p16_512_tile3x3_stage2.toml \
    --out /your/init/checkpoint
```

The run takes 4 nodes of 4 GPUs, launched as stage 1 is. From the last stage-1
checkpoint:

```bash
sbatch --job-name=iu-stage2 examples/image_understanding/scripts/train_stage.sh \
    stage2 /your/stage2/dir /your/stage1/dir/step_50000
```

From a converted `.pt`, pass `/your/init/checkpoint` as the load path instead.

Keep the launch scripts' malloc settings (`MALLOC_MMAP_THRESHOLD_=1048576`,
`MALLOC_TRIM_THRESHOLD_=4194304`) in this run's environment: without them each loader
worker keeps the heap its tiling temporaries grew, and its memory rises with every sample
until the node runs out of host memory hours into the run
([Environment variables](../../docs/reference/environment-variables.md#glibc-malloc-loader-worker-memory)).

The mixture file and the run's settings for it (`[vlm]`, `data.pack_sequences`,
`train.batch_size = 1`) are checked before training starts. The run saves every
1000 steps and keeps the last three checkpoints.

## Launch the stages on SLURM

`scripts/train_stage.sh` is the job script of both stages: 4 whole nodes of 4
GPUs with 1400 GB of host memory each, one task per GPU, the stage's preset and
mixture, and `scripts/slurm/multinode.sh`'s rendezvous, NCCL and glibc malloc
settings. Fill in its `<partition>` and `<account>` (or pass `--partition` and
`--account` to `sbatch`), set `--mem` to what your nodes hold, edit the
mixture's placeholder paths, and submit from the repository root with the stage,
the directory it saves to and the checkpoint it starts from; any further arguments
are `--section.key=value` overrides. `CONFIG` and `MIXTURE` replace the stage's
preset and mixture.

A stage outlasts one job's time limit, so submit a chain of jobs, each starting
once the one before it ends, whatever its exit status. Every job resumes from the
latest checkpoint in the stage's directory, and one that finds the stage already
at `max_steps` exits at once without training, so a chain may be longer than it
needs to be (the job counts below are an example). Give each chain its own job
name:

```bash
S=examples/image_understanding/scripts/train_stage.sh
prev=$(sbatch --parsable --job-name=iu-stage1 $S stage1 /your/stage1/dir /your/backbone/checkpoint)
for i in 1 2 3; do
    prev=$(sbatch --parsable --job-name=iu-stage1 --dependency=afterany:$prev \
        $S stage1 /your/stage1/dir /your/backbone/checkpoint)
done
for i in 1 2 3 4 5 6; do
    prev=$(sbatch --parsable --job-name=iu-stage2 --dependency=afterany:$prev \
        $S stage2 /your/stage2/dir /your/stage1/dir/step_50000)
done
```

A job with no checkpoint to resume in its directory and no DCP checkpoint at its
load path (a stage-2 job whose stage 1 has not reached `step_50000`, say) does not
start training: it cancels the pending jobs that depend on it, directly or through
another pending job (the rest of its chain), and fails. Other chains are left
alone, whatever their job names.

`EVAL_TASKS` and `EVAL_OUTPUT` turn on [evaluation during
training](#evaluate-during-training), with `scripts/submit_eval.sh` as the
`--eval-command`:

```bash
EVAL_TASKS=/your/tasks.toml EVAL_OUTPUT=/your/stage2/evals EVAL_EVERY=5000 \
    sbatch --job-name=iu-stage2 examples/image_understanding/scripts/train_stage.sh \
    stage2 /your/stage2/dir /your/stage1/dir/step_50000
```

`submit_eval.sh` passes over every saved step that is not a multiple of
`EVAL_EVERY` (5000 unless set), so pick a multiple of `checkpoint.interval`. For
the others it hard-links the step directory into `EVAL_SNAPSHOT_DIR` (by default
the stage's directory with `-eval-snapshots` appended, which must be on the same
filesystem) and submits `EVAL_JOB_SCRIPT` (by default
`configs/evaluate_checkpoint.sbatch`, which needs its placeholders filled in) on
the snapshot, so `checkpoint.keep_last_n` cannot remove a checkpoint while its
evaluation waits in the queue. The snapshots are kept; remove them once their
evaluations are done.

The job script sets `OMP_NUM_THREADS=1` unless it is already set, and leaves CPU
binding to SLURM's default. With neither (`srun --cpu-bind=none` and no
`OMP_NUM_THREADS`), each rank's OpenMP pool spans the whole node, the four ranks
of a node contend for its cores, and the CPU `torch.stack` of a packed row's image
views in the training process took 1.3 to 2.4 s instead of under 50 ms while the
other ranks waited in FSDP all-gathers. In stage 2, one-node probes took 5.3 to
5.8 s a step with neither, 2.4 to 2.9 s with CPU binding alone, and 1.83 to
2.15 s with `OMP_NUM_THREADS=1`; on 4 nodes the median step went from 6.67 s to
2.05 s with `OMP_NUM_THREADS=1`, and binding on top of it changed nothing (2.04 s).

## Evaluate a checkpoint

`evaluate_checkpoint.py` decodes an answer for every row of each task's split
with a saved checkpoint and scores it. It takes the config the checkpoint was
trained with and the overrides that run used, a run directory (its latest
checkpoint is evaluated) or one step directory, a task file (next section) and
an output directory:

```bash
uv run torchrun --nproc_per_node=4 examples/image_understanding/evaluate_checkpoint.py \
    <config.toml> --checkpoint /your/run/dir --tasks <tasks.toml> \
    --output /your/results/dir --batch-size 32
```

The model is built from the config and loads the checkpoint's weights; every
rank holds all of it, whatever parallelism the run trained with. The language
model and the adapter compute in the dtype of `train.compute_precision`, the image
encoder in `vision_encoder.mixed_precision` when that is set and otherwise in
the dtype it loads in. The decode takes a `joint_decoder`, so another arch or a
`[video]` config is refused before anything is built. So is
`model.moe.capacity_factor > 0`, which drops tokens by what else is in the batch.
A save from pipeline parallelism
(`distributed.pp > 1`) is refused too: it holds one set of shards per stage, and
every rank here loads the whole model from one set.

The inputs are training's. Each document goes through the training
`ChatRenderer`: the prompt is the generation prompt it puts before the
assistant's reply (with Qwen3's template, ending in the empty think block, even
when training trained that block with `train_reply_prefix`), and every image is
preprocessed as in a training sample, cut into views per `vlm.tile_grid`. A
document may hold any number of images, none included; one with several turns
stops the run (`evaluation/inputs.py` is where a document becomes model inputs).
A run trained on a mixture is evaluated with `--mixture=<file>`: its `[render]`
options (`lead_space`, say) shape the prompt, and its `[packing]` `view_groups`
lets each view's tokens see each other as training did.

Decoding is greedy. Each row of a batch is one document laid out as a packed
training row lays it out (every view's tokens, then the text, padding last),
each view is encoded once, and a row ends at the turn end or EOS, or after the
task's `max_new_tokens`. The batch runs once into a KV cache, and each later step
runs only the new token of every row still decoding. Attention runs on SDPA
whatever the config's `model.attention_backend`, as the cached keys grow with
every step. A split is cut into consecutive
batches, the ranks take them in turn, and rank 0 merges the rows, each scored
once. Every batch holds the same rows whatever the number of ranks, so with one
`--batch-size` the scores are the same on any number of GPUs of one kind. Causal
attention keeps a row independent of its batch in exact arithmetic; across batch
sizes the scores match up to floating-point (bf16) numerics, which can flip a
close argmax. On a GPU the decode runs SDPA's memory-efficient kernel whatever
`model.sdpa_backend` says, so view-group masks do not land on different kernels
from one run to the next, which would break near-ties differently;
`model.flash_attention_impl`, which runs behind the flash kernel, is dropped.

A row is scored as it is or counted under a reason, never changed to fit:

- `unreadable_row`: the reader passed over the row because its image does not
  decode. The row it moved on to is not scored in its place.
- `prompt_too_long`: the document and `max_new_tokens` do not fit what training
  lays out: `train.seq_len` positions for the views and text of a packed run
  (`model.max_seq_len` for an unpacked one), and `vlm.max_text_len` for the text,
  which the core pipeline cuts to that length packed or not. A run trained on a
  mixture (`--mixture`) rendered its documents uncut, so its text has no cap.
- `unrenderable_row`: the chat template does not lay the row out as training
  does (a `conversation` document whose turn the template mangles), so training
  passes over it too. Its record holds the error text.

A task's rows are the rows its reader yields: a reader that drops rows when it
loads a split (a row with no question or no answer, for one) does so before the
evaluation and does not count them. A reader that passes over rows while it is
read must say so, either through `read_with_index`, which returns the index of
the row it read with the document, or through a `skipped` count that moves
whenever it passes over a row. A reader that gives up after a run of unusable
rows raises `NoUsableRowError` (what `first_usable` raises); each such row is
counted as `unreadable_row`, and any other error fails the run.

The prediction that is scored is the generation decoded with special tokens
skipped and nothing else cleaned up; the scorers normalize their own input. The
predictions file keeps the raw `generation` beside it.

A task's metrics are over its scored rows, with the counts beside them. A
scorer that rates a split's rows together, as `cider` does, rates them on
rank 0 once they are merged, and each row's record then holds the score it got
among them. A missing image file, a task whose cap leaves no room for any
prompt, or a task with no scored row fails the run.

```
/your/results/dir/
├── predictions/<task>.jsonl   # per row: question, references, generation, prediction, score
├── metrics.json               # <task>/<metric> to value
└── results.json               # per task: metrics, rows (its reader's), samples, skips by reason
```

When an evaluation starts, before the config and the task file are loaded, the
files of the last one are removed from the output directory: `results.json`
first, then `metrics.json` and the `predictions/*.jsonl` files; nothing else
there is touched. `results.json` is written last, so it is there only for an
evaluation that finished, and a failed one leaves no file of an earlier one; it
names the step directory it evaluated. Each file is written to a sibling of its
own and renamed into place, so none is ever half written, even when two
evaluations write the same output directory at once. When that checkpoint's
`metadata.json` records an MLflow run, rank 0 then appends the metrics to it as `eval/<task>/<metric>` at the checkpoint's
step. `--no-publish` turns that off, and a failure to publish is a warning with
the command that publishes `metrics.json` later, never a failed evaluation.

## Evaluate during training

`train.py` can evaluate every checkpoint the run saves, as the run goes on. It is
off unless `--eval-tasks`, `--eval-command` and `--eval-output` are all given, and
training is then exactly what it is without them:

```bash
uv run torchrun --nproc_per_node=4 examples/image_understanding/train.py <config.toml> \
    --eval-tasks <tasks.toml> --eval-output /your/results/root \
    --eval-command "sbatch --job-name=eval-{step} \
        examples/image_understanding/configs/evaluate_checkpoint.sbatch \
        {config} {checkpoint} {tasks} {output} {overrides}"
```

`--eval-command` is a template for the command that evaluates one checkpoint.
Its placeholders are `{config}` and `{tasks}` (the two files above), `{checkpoint}`
(the step directory), `{step}`, `{output}` (that step's directory under
`--eval-output`, `step_<N>`) and `{overrides}`, which stands for the run's
`--section.key=value` overrides as separate arguments, so the evaluation builds the
model the run trained, led by `--mixture=<file>` (made absolute) when the run trains
on one, so the evaluation renders as training did. `{checkpoint}` and `{output}` are
required. Every path is
filled in absolute, and the task file's own relative paths are taken from its
directory, so the command may change directory, as the job script below does;
relative paths in the config are read from the working directory, as in training.
The template is split into arguments first and the placeholders filled in
afterwards, so a path with a space is still one argument, and it is run without a
shell.

The command should submit the evaluation and return, as `sbatch` does: nothing
limits how many evaluations start at once, and every step that is due at the same
moment starts then, for example each complete step a resumed run finds. A SLURM
user passes an `sbatch` line, as above, so each evaluation is its own job, on GPUs
of its own, that outlives the run;
`examples/image_understanding/configs/evaluate_checkpoint.sbatch` is a job script
to copy, with placeholders for the partition, account and environment. Anyone else
passes a local script, which is started detached and keeps running when the run
ends. A local script runs on the training job's node and shares its GPUs, so it
slows training while it evaluates, and it should queue its evaluations itself
rather than run each one as it is started.

Everything is checked before the run builds anything: the task file, the config (the
evaluator decodes the same runs as above), the template and its program, the output
root, and the other arguments, each of which must be a `--section.key=value`
override, since the evaluations get the same overrides and refuse anything else. A
mistake stops the run with the valid options named.

The hook is rank 0's alone and training never waits on it while it trains: apart
from one look at the checkpoint directory when training begins, the training thread
only puts a message on a queue, and a worker thread does everything else, so no
filesystem call or scheduler call is on the step path. A saved step is launched
once its directory is complete on disk, which is when the DCP `.metadata`,
`train_state.pt` and `metadata.json` are all there, and not before: with
asynchronous checkpointing the directory is still being written when the loop moves
on, so the worker checks for it again every few seconds, with three `stat` calls,
and once more when the loop ends, after it has drained the last save. A launch is
started and left, detached and without the training run's rendezvous variables
(`RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`, `SLURM_PROCID`, `SLURM_NTASKS`
and the other per-process and `TORCHELASTIC_*` ones), so an
evaluator or an `sbatch` job starts its own process group. Every other variable is
inherited, the rest of the run's `SLURM_*` variables and `CUDA_VISIBLE_DEVICES`
included: an `sbatch` job gets its own from the scheduler, but a local script
shares the run's, so it should set the device it evaluates on. A checkpoint the
shutdown handler saves outside the loop is found by the last look and by the next
run's first look.

A step's output directory holds `launch.log`, the command's output (the job id, for
`sbatch`), and two records that each name the step directory they are for:
`launched.json`, written once the command has exited with status 0 (for `sbatch`,
once the job is queued), and the evaluator's `results.json`. The worker reads each
command's exit status as it goes, without waiting. A step is started unless a record
of it counts: one that names its step directory, through a symlink too, or one that
cannot be read, which is a warning naming the file to delete to evaluate the step
again. A record of another checkpoint does not count: after a rollback to a new
`checkpoint.dir` with the same `--eval-output`, each step is evaluated again, with a
warning naming both directories. So a run takes up the complete steps already on
disk when it begins and evaluates what no run recorded, and within a run no step is
started twice at once. Across runs one can be, since output directories are named
by step: after a rollback, an evaluation the old run queued can still be running in
`step_<N>` when the new run's evaluation of that step starts there, and the one that
starts later removes the other's files. So give a rollback a fresh `--eval-output`.
An automatic rollback (`train.nan_max_rollbacks`) stays in the same `checkpoint.dir`, so
the steps it saves again after the checkpoint it returns to land in the same `step_<N>`
directories, whose records from before the rollback still count: those steps are not
evaluated again. Between runs, remove their output directories to evaluate them again.

A command that cannot be started, or that exits non-zero, is a warning (naming
`launch.log` for an exit status) and leaves no record. Its step is tried again at
the next save and at the end of training, at most three times in a run; after the
last try a warning says the step is left to a later run, which tries it again since
nothing records it. A step that was pruned before it was complete, or never
completed, is skipped with a log line.

When training ends, the worker takes its last look, and then the training thread
waits for the commands still running, both within a minute of the end of training,
and records the ones that exit 0. A command still running after that, as a local
evaluation usually is, gets a warning that its launch is not recorded: a later run
launches the step again unless a `results.json` exists by then. A crash before a
command's exit status is read can likewise make a later run launch a step a second
time. That is safe: an evaluation removes the files of the last one when it starts
and writes each file whole, so two evaluations of a checkpoint that overlap leave
whole files from one or the other.

When training begins, the hook finds the step the run resumed from as the run found
it, with `resolve_resume_path`: the checkpoint the `latest` link names while it is a
complete save, otherwise the newest complete step directory; when there is none,
every step directory on disk counts as above it. The run may save a step above it
again, over that step's directory: with asynchronous checkpointing, a crash after a
save completed but before `latest` moved to it leaves such a step; so does a resume
that falls back below a checkpoint that lost files after its save; and on a fresh
start every step directory on disk is one.
Each such step is deferred: it is evaluated once a later step has been saved, or at
the end of training, never while it may be half rewritten. If the run does save it
again, it holds new weights, so its earlier `results.json` and `launched.json` are
removed, with a warning, and it is evaluated again. A run that resumes from step 0
of a dynamic checkpoint window does not save step 0 again, unless that step has no
`train_state.pt`: the run then saves step 0 again with the weights it loaded, so
that step is deferred too, and its records still count. If the step directories
cannot be looked at when training begins, which ones exist is unknown, so every step
the run saves is treated as one it saves again, with a warning.

The evaluator reads a step directory while the run goes on, and the run removes old
ones (`checkpoint.keep_last_n`). Keep as many as the evaluations in flight need,
or the evaluator stops on a directory that is gone.

## Evaluation tasks and scorers

`evaluation/` also holds what an evaluation run is made of: the tasks to run and
the scorers of their answers.

The board, below, is the set of nine evaluations this recipe's runs are reported
on: A-OKVQA, DocVQA, TextVQA, ChartQA human and machine, PixMo pointing and
counting, GSM8K and MMLU, each with a fixed prompt, answer cap and scorer.
`configs/eval_tasks.toml` holds them. Where the board's scoring departs from a
task's published metric, the scorers here follow the board, so their numbers
compare with the recipe's reported ones; each such departure is noted with its
scorer.

- `tasks.py`: `load_tasks` reads a TOML task file into frozen `EvalTask`s. A task
  has a unique `name`, a `reader` (a `testbed.py` loader, `realworldqa`, or
  one of `readers.py`) with that loader's arguments in `reader_args`, a
  `scorer`, and `max_new_tokens`, the cap on a decoded answer. `reader_args`
  is a read-only copy. The file is checked as
  it loads, before a reader opens anything: an unknown key, reader or scorer, an
  unknown or missing reader argument, a required reader parameter that cannot be
  given by keyword, and a value of the wrong TOML type for a parameter annotated
  `str`, `Path`, `bool`, `int` or `float` (alone or with `None`) are refused with
  the valid ones listed. Nothing else is judged at load: other annotations,
  nested values and every limit on a value (a count of at least 1, say) are
  checked by the reader itself when `build_reader` constructs it. A relative
  path given to a reader parameter annotated `Path`, as the testbed loaders'
  `annotation_file` and `image_root` and `realworldqa`'s `dataset_dir` are, is
  taken from the task file's directory, so a task file reads the same data from
  any working directory.
- `readers.py`: the splits no training source reads. `pixmo_points_eval` asks
  "Point to the {label}." of each PixMo pointing image and gives `reference(row)`,
  the row's object masks, read from its line only when scored. `pixmo_count_eval`
  asks "How many {label} are in the image?". `gsm8k` and `mmlu` are text-only,
  from their test parquet files: GSM8K's answer is the number after the
  solution's `####`, and MMLU's question lists the options as `A.` to `D.`,
  then "Answer with the letter of the correct option.", answered by the letter.
  `testbed.py`'s `aokvqa` reads A-OKVQA with every direct answer kept.
  `mathvista` reads a MathVista split's parquet file as Hugging Face publishes
  it (`AI4Math/MathVista`, whose `testmini` split holds the 1,000 problems with
  answers; CC BY-SA 4.0, for use as a test set only), images included, so
  nothing is converted first. A problem asks its `query`, the question with its
  hint and lettered options, as the recipe asks it, and `reference(row)` is the
  problem (`MathVistaReference`): its answer, question and answer types,
  options, precision and query. Every row is checked as the file loads, so a
  split without answers, as the test split is, or a problem the scorer could not
  score is refused with its `pid` named; an image that does not decode is passed
  over. Its `extractor_device` (`cpu` by default, or a CUDA device) is where the
  answer extractor of `mathvista_accuracy` runs; any other device, or a CUDA
  device the process does not have, is refused before the split is read.
- `scorers.py`: a scorer rates one prediction against a sample's reference
  answers with a value in [0, 1], and a task's score is the mean over its
  samples. A reader with a `reference(row)` method gives the reference instead.
  The text scorers take the prediction as a `str` and the references as
  a non-empty sequence of `str`; anything else raises before any scoring, naming
  the argument. `get_scorer` returns one by name; its `score` rates a sample and its
  `aggregate` turns a task's sample scores into the task's metrics.
  - `cider` (COCO Captions, Flickr30k): CIDEr-D (Vedantam, Zitnick and Parikh,
    CVPR 2015) with n-grams of one to four words and sigma 6: n-gram counts
    weighted by inverse document frequency over the references of the split's
    scored rows, compared for each n as a cosine with the prediction's counts
    clipped to the reference's, a Gaussian penalty on the difference in length,
    averaged over the references and the four n, times 10. The weights need
    every row, so the rows are scored together on rank 0 once they are merged
    (the scorer's `corpus`): each row's record holds its own CIDEr-D under the
    split's weights, and the task's score, the mean of the rows', is the
    split's CIDEr-D. It can exceed 1, and a split of one row scores 0. As in
    the recipe, the prediction and the references are split on whitespace as
    written, so case and punctuation count (`yak.` is not `yak`); the standard
    COCO caption evaluation first lowercases them and drops punctuation with
    its PTB tokenizer, so these numbers differ from its. On the same raw
    strings they match pycocoevalcap's `Cider`. The `coco_captions` reader asks
    each image the task's `prompt` and keeps all of its captions as the
    references.
  - `vqa_accuracy` (VQAv2, TextVQA): each annotator is left out in turn, the
    prediction scores `min(1, m / 3)` against the `m` remaining annotators who
    gave the same answer, and the score is the mean over those rounds, after the
    official answer normalization (`vqa_normalization.py`) of the prediction and
    of every reference, whether or not the references agree. With ten references,
    three matching annotators score 0.9 and four score 1. Four or more references
    can reach 1, and a single reference scores 0, as in the official evaluation,
    so data with one answer per question needs another scorer.
  - `anls` (DocVQA): the similarity `1 - NL` to the closest reference, where `NL`
    is the Levenshtein distance over the longer length, and 0 once `NL` is above
    0.5. A similarity of exactly 0.5 scores 0.5, as in the docvqa.org evaluation
    script and lmms-eval; this departs from the recipe's `DOCVQAScorer`, which
    scores it 0 (`nl < tau`). Case is ignored, and whitespace is collapsed
    first: none at either end, and each run inside one space.
  - `relaxed_accuracy` (ChartQA): 1 for a number within 5 percent of a numeric
    reference, or for text equal to a reference but for case, surrounding
    whitespace and trailing `?`, `.` and `!`, applied in that order, so
    `"yes !"` becomes `"yes "`. A number is what `float` parses, and a trailing
    `%` makes hundredths, as in Pix2Struct's relaxed correctness: `45%` matches
    `0.45` and `45.1%` but not `45`. `1,000` is text, while `1_000` is 1000.
  - `realworldqa_accuracy` (RealWorldQA): lmms-eval 0.7.4's rule. A reference
    that is a letter from A to D names an option, and the prediction matches it
    when `extract_mcq_answer` picks that letter out of it: `B. Left`, `(B)`,
    `**B**` and `The answer is B` all match `B`, while `A or B` matches
    neither. Any other reference must equal the prediction lowercased, stripped
    of surrounding whitespace and then of trailing periods, so `Downhill.`
    matches `Downhill` and `Downhill!` does not. `extract_mcq_answer` is
    adopted from lmms-eval under the Apache License 2.0, as the docstring of
    `scorers.py` records.

  - `exact_vqa_accuracy` (A-OKVQA): `min(1, m / 3)` for the `m` direct answers
    the prediction equals exactly, nothing normalized; the reader keeps the
    direct answers as written, blank ones included. As on the board, every val
    question is scored, the 70 of 1145 marked `difficult_direct_answer` included,
    which the official direct-answer evaluation leaves out (about 2 points lower
    on the correct choices), and each row needs an `image` path, which the
    released annotation files give as `image_id`.
  - `count_accuracy` (PixMo counting): the stated count is the `N` of "I count
    N", else the last integer outside point tags; `accuracy` is whether it is the
    reference count and `mae` how far off it is (the whole count without one). A
    tag cut off before its `>` is read as text, so its last coordinate digit can
    be taken for the count, as on the board.
  - `points_in_masks` (PixMo pointing): the points of every `<point>`/`<points>`
    tag, in percent, land on the nearest mask pixel; `precision` is the share
    inside any object, `recall` the share of objects hit, `count_mae` the gap
    between the counts of points and objects. This is the board's rule, not the
    published one (Molmo, Deitke et al. 2024, appendix D): points are not matched
    one-to-one to objects, so several points on one object all count as inside,
    and a row with no target, stored as one empty mask, counts as one object and
    scores 0 even for a correct "not present" answer.
  - `final_number` (GSM8K): 1 when the last number, commas dropped, equals the
    reference.
  - `choice_letter` (MMLU): 1 when the first standalone capital `A` to `D` is the
    reference letter.
  - `mathvista_accuracy` (MathVista): 1 when the answer a reply gives, extracted
    and normalized after MathVista's `extract_answer.py` and
    `calculate_score.py`, is the reference answer. An empty reply gives no
    answer; a multiple-choice reply that is exactly an option, or the reply to an
    integer or float problem that `int` or `float` reads whole, is taken as it
    is; any other reply goes to an extractive question-answering model,
    `google/bigbird-base-trivia-itc`, asked the problem's query with the reply as
    the context. Then for multiple choice an option's letter, or the letter in
    `(b)`, gives that option and anything else the option the fewest Levenshtein
    edits away, so an empty reply picks the shortest option; an integer answer is
    read through `float` and truncated, a float answer rounded to its precision,
    and a list answer kept as extracted. As in the recipe, which departs from the
    official code here, the model replaces the official GPT-4 extraction, a
    failed extraction stops the evaluation instead of giving no answer, and the
    answers are compared as text. The model's files (about 530 MB, at a pinned
    revision) are downloaded to the Hugging Face cache the first time a MathVista
    task is evaluated: every rank fetches them once it has checked the task's
    split, in the step where it fetches the tokenizer, before anything is
    decoded, and a download that fails stops the evaluation there on every rank.
    As with the tokenizer, a rank whose download blocks holds the others in that
    step, so for a run over several nodes fetch the files beforehand
    (`EXTRACTOR_MODEL`, `EXTRACTOR_REVISION` and `EXTRACTOR_FILES` in
    `extraction.py`). Each rank loads the model from them when one of its rows
    first needs it, as each rank scores its own rows; a reply needing no
    extraction loads nothing, and MathVista tasks on the same device share one
    extractor (a bare `cuda` is the rank's current CUDA device), so a process
    loads the model at most once per device. A question over 3,964 tokens with
    a reply too long to fit one window beside it, on which the tokenizer would
    abort (or, from 4,093 question tokens, raise its own truncation error), gets
    a plain error from the extractor instead (testmini's longest query is 281
    tokens).
    transformers 5 has
    no question-answering pipeline, so `extraction.py` reads the span as the
    transformers 4 pipeline the recipe calls does, with the same tokenizer, built
    from the model's SentencePiece file with `protobuf` (the `sentencepiece`
    package is not needed). Two things differ from the recipe: the model attends
    fully at every length, where BigBird's block-sparse attention turns full only
    from its first short input, which made the recipe's extraction depend on the
    order rows are scored in; and a reply of only whitespace gives no answer,
    where the recipe's pipeline finds none and the recipe stops the evaluation.

`configs/eval_tasks.toml` is a sample with COCO Captions (Karpathy val, 5,000
images) and Flickr30k (val, 1,014 images), each capped at the recipe's 100 and
asked "Provide a short caption for the image.", as the training mixtures ask
for a caption, VQAv2 (10), the nine tasks of the
board, with its caps: A-OKVQA 10, DocVQA 50, TextVQA 75, ChartQA human and
machine 50, PixMo pointing 75 and counting 20, GSM8K 256 and MMLU 10,
RealWorldQA (16), and MathVista testmini (the recipe's 100). The
PixMo caps are short for answers in the trained point-then-count format, which
lists a point tag before the count (two to ten objects take about 50 to 180
tokens with Qwen3's tokenizer), so such answers are cut before their count or
past four points; they are kept to score as the board does, and a task file
that raises them (to 256, say) scores those answers whole. The sample's paths are
placeholders:

```toml
[[tasks]]
name = "docvqa"
reader = "docvqa"
scorer = "anls"
max_new_tokens = 50

[tasks.reader_args]
annotation_file = "path-to-docvqa-annotations"
image_root = "path-to-docvqa-images"
```

RealWorldQA is read as the Hugging Face Hub publishes it (`xai-org/RealworldQA`,
CC BY-ND 4.0): one `test` split of 765 questions, each about one image and with
one reference answer, in parquet shards that hold the images. Its card says the
set will grow, so download it once at the revision of these 765 rows and point
the task's `dataset_dir` at the download:

```bash
hf download xai-org/RealworldQA --repo-type dataset \
    --revision 17e7f75e092e47169732462ea3cdfebe911105dd --local-dir path-to-realworldqa
```

`evaluation/realworldqa.py` reads the shards, `data/test-<i>-of-<n>.parquet`, in
order and refuses a directory where one is missing, so a partial download is
never scored. The question, stripped of surrounding whitespace, is the prompt:
it ends with its own answer instruction, a single word or number, or the letter
of an option. As in lmms-eval 0.7.4, the answer is decoded greedily, capped at
16 tokens and scored with `realworldqa_accuracy`. The score matches lmms-eval
0.7.4's, and the one difference left is the data: lmms-eval reads
`lmms-lab-encoder/RealWorldQA`, while this task reads `xai-org/RealworldQA` at
the pinned revision.

A reader is an entry of `READERS` and a scorer an entry of `SCORERS`, so a new
one is added there. A scorer may report several named components per sample and
aggregate them its own way; the default is the mean of each component. A scorer
whose sample scores depend on the whole split, as CIDEr-D's do, sets `corpus`,
which rates the split's scored rows together on rank 0.

## Roadmap

What the recipe still needs. Each lands as its own change in this directory,
or in core where it belongs:

- Training sources (COCO, VQAv2, TextVQA, DocVQA, ChartQA, PixMo, FineVision,
  DataComp), chat-template rendering with the loss on the assistant turns only
- Typed stage contract and pinned source manifest, which fix the stage presets
- Per-module learning rates and schedules
- Run-comparison metrics: documents seen, token counts, MFU with the encoder

## Tests

The tests live outside the repo's `tests/` tree (the main suite's
`testpaths`), so run them by path. They need no GPU; the renderer
tests download the `Qwen/Qwen3-0.6B` tokenizer once:

```bash
uv run pytest examples/image_understanding/tests
```

CI runs them on pushes and PRs that touch `examples/image_understanding/`.
