import React from 'react';
import { ConfigDoc } from '@/types';
import { IoFlaskSharp } from 'react-icons/io5';

const docs: { [key: string]: ConfigDoc } = {
  'config.name': {
    title: 'Training Name',
    description: (
      <>
        The name of the training job. This name will be used to identify the job in the system and will the the filename
        of the final model. It must be unique and can only contain alphanumeric characters, underscores, and dashes. No
        spaces or special characters are allowed.
      </>
    ),
  },
  gpuids: {
    title: 'GPU ID',
    description: (
      <>
        This is the GPU that will be used for training. Only one GPU can be used per job at a time via the UI currently.
        However, you can start multiple jobs in parallel, each using a different GPU.
      </>
    ),
  },
  'config.process[0].trigger_word': {
    title: 'Trigger Word',
    description: (
      <>
        Optional: This will be the word or token used to trigger your concept or character.
        <br />
        <br />
        When using a trigger word, If your captions do not contain the trigger word, it will be added automatically the
        beginning of the caption. If you do not have captions, the caption will become just the trigger word. If you
        want to have variable trigger words in your captions to put it in different spots, you can use the{' '}
        <code>{'[trigger]'}</code> placeholder in your captions. This will be automatically replaced with your trigger
        word.
        <br />
        <br />
        Trigger words will not automatically be added to your test prompts, so you will need to either add your trigger
        word manually or use the
        <code>{'[trigger]'}</code> placeholder in your test prompts as well.
      </>
    ),
  },
  'config.process[0].network.pretrained_lora_path': {
    title: 'Pretrained LoRA',
    description: (
      <>
        Optional: path to a LoRA or LoKr checkpoint to use as the starting weights for this training run. The file is
        loaded before training begins, so the job can refine an existing adapter instead of starting from scratch.
        <br />
        <br />
        Use the fork button on a checkpoint in a completed or running job to open a copy of that job with this field
        already filled in. The path must point to an existing checkpoint file, usually a <code>.safetensors</code> file
        inside a job folder or the models folder.
      </>
    ),
  },
  'config.process[0].model.name_or_path': {
    title: 'Name or Path',
    description: (
      <>
        The name of a diffusers repo on Huggingface or the local path to the base model you want to train from. The
        folder needs to be in diffusers format for most models. For some models, such as SDXL and SD1, you can put the
        path to an all in one safetensors checkpoint here.
      </>
    ),
  },
  'datasets.control_path': {
    title: 'Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training. The control images will be
        resized to match the training images.
      </>
    ),
  },
  'datasets.multi_control_paths': {
    title: 'Multi Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training.
        <br />
        <br />
        For multi control datasets, the controls will all be applied in the order they are listed. If the model does not
        require the images to be the same aspect ratios, such as with Qwen/Qwen-Image-Edit-2509, then the control images
        do not need to match the aspect size or aspect ratio of the target image and they will be automatically resized
        to the ideal resolutions for the model / target images.
      </>
    ),
  },
  'datasets.num_frames': {
    title: 'Number of Frames',
    description: (
      <>
        This sets the number of frames to shrink videos to for a video dataset. If this dataset is images, set this to 1
        for one frame. If your dataset is only videos, frames will be extracted evenly spaced from the videos in the
        dataset.
        <br />
        <br />
        It is best to trim your videos to the proper length before training. Wan is 16 frames a second. Doing 81 frames
        will result in a 5 second video. So you would want all of your videos trimmed to around 5 seconds for best
        results.
        <br />
        <br />
        Example: Setting this to 81 and having 2 videos in your dataset, one is 2 seconds and one is 90 seconds long,
        will result in 81 evenly spaced frames for each video making the 2 second video appear slow and the 90second
        video appear very fast.
      </>
    ),
  },
  'datasets.do_i2v': {
    title: 'Do I2V',
    description: (
      <>
        For video models that can handle both I2V (Image to Video) and T2V (Text to Video), this option sets this
        dataset to be trained as an I2V dataset. This means that the first frame will be extracted from the video and
        used as the start image for the video. If this option is not set, the dataset will be treated as a T2V dataset.
      </>
    ),
  },
  'datasets.do_audio': {
    title: 'Do Audio',
    description: (
      <>
        For models that support audio with video, this option will load the audio from the video and resize it to match
        the video sequence. Since the video is automatically resized, the audio may drop or raise in pitch to match the
        new speed of the video. It is important to prep your dataset to have the proper length before training.
      </>
    ),
  },
  'datasets.audio_normalize': {
    title: 'Audio Normalize',
    description: (
      <>
        When loading audio, this will normalize the audio volume to the max peaks. Useful if your dataset has varying
        audio volumes. Warning, do not use if you have clips with full silence you want to keep, as it will raise the
        volume of those clips.
      </>
    ),
  },
  'datasets.audio_preserve_pitch': {
    title: 'Audio Preserve Pitch',
    description: (
      <>
        When loading audio to match the number of frames requested, this option will preserve the pitch of the audio if
        the length does not match training target. It is recommended to have a dataset that matches your target length,
        as this option can add sound distortions.
      </>
    ),
  },
  'datasets.augmentations': {
    title: 'Dataset Augmentations',
    description: (
      <>
        Optional albumentations transforms applied on the fly to this dataset's images. Each entry has a{' '}
        <code>method</code> and an optional <code>params</code> mapping. The method name must exist in the installed
        albumentations version.
        <br />
        <br />
        <pre className="overflow-x-auto rounded bg-gray-950 p-2 text-xs text-gray-300">{`augmentations:
  - method: RandomBrightnessContrast
    params:
      brightness_limit: 0.12
      contrast_limit: 0.1
      p: 0.7
  - method: GaussianBlur
    params:
      blur_limit: [3, 3]
      p: 0.2`}</pre>
        Augmentations are applied per sample, so the same image can look different on every step. Latent caching is
        disabled for a dataset while augmentations are enabled, because the augmented pixels cannot be reused from the
        cache. Spatial transforms can also be replayed onto control images when that option is enabled.
        <br />
        <br />
        Use the visual rows to edit common values, or the raw editor to paste an existing YAML/JSON list. Presets are
        starting points and can be combined with additional transforms.
      </>
    ),
  },
  'datasets.flip': {
    title: 'Flip X and Flip Y',
    description: (
      <>
        You can augment your dataset on the fly by flipping the x (horizontal) and/or y (vertical) axis. Flipping a
        single axis will effectively double your dataset. It will result it training on normal images, and the flipped
        versions of the images. This can be very helpful, but keep in mind it can also be destructive. There is no
        reason to train people upside down, and flipping a face can confuse the model as a person's right side does not
        look identical to their left side. For text, obviously flipping text is not a good idea.
        <br />
        <br />
        Control images for a dataset will also be flipped to match the images, so they will always match on the pixel
        level.
      </>
    ),
  },
  'train.unload_text_encoder': {
    title: 'Unload Text Encoder',
    description: (
      <>
        Unloading text encoder will cache the trigger word and the sample prompts and unload the text encoder from the
        GPU. Captions in for the dataset will be ignored
      </>
    ),
  },
  'train.cache_text_embeddings': {
    title: 'Cache Text Embeddings',
    description: (
      <>
        <small>(experimental)</small>
        <br />
        Caching text embeddings will process and cache all the text embeddings from the text encoder to the disk. The
        text encoder will be unloaded from the GPU. This does not work with things that dynamically change the prompt
        such as trigger words, caption dropout, etc.
      </>
    ),
  },
  'model.multistage': {
    title: 'Stages to Train',
    description: (
      <>
        Some models have multi stage networks that are trained and used separately in the denoising process. Most
        common, is to have 2 stages. One for high noise and one for low noise. You can choose to train both stages at
        once or train them separately. If trained at the same time, The trainer will alternate between training each
        model every so many steps and will output 2 different LoRAs. If you choose to train only one stage, the trainer
        will only train that stage and output a single LoRA.
      </>
    ),
  },
  'train.switch_boundary_every': {
    title: 'Switch Boundary Every',
    description: (
      <>
        When training a model with multiple stages, this setting controls how often the trainer will switch between
        training each stage.
        <br />
        <br />
        For low vram settings, the model not being trained will be unloaded from the gpu to save memory. This takes some
        time to do, so it is recommended to alternate less often when using low vram. A setting like 10 or 20 is
        recommended for low vram settings.
        <br />
        <br />
        The swap happens at the batch level, meaning it will swap between a gradient accumulation steps. To train both
        stages in a single step, set them to switch every 1 step and set gradient accumulation to 2.
      </>
    ),
  },
  'train.force_first_sample': {
    title: 'Force First Sample',
    description: (
      <>
        This option will force the trainer to generate samples when it starts. The trainer will normally only generate a
        first sample when nothing has been trained yet, but will not do a first sample when resuming from an existing
        checkpoint. This option forces a first sample every time the trainer is started. This can be useful if you have
        changed sample prompts and want to see the new prompts right away.
      </>
    ),
    href: '/docs?a=sample-prompts',
  },
  'model.low_vram': {
    title: 'Low VRAM',
    description: (
      <>
        Load the transformer and text encoder in a way that avoids holding a second full copy on the GPU while the
        model is quantized and LoRAs are fused. This changes startup, not the training loop: placement during training
        is decided by what each phase needs, so the text encoder still lives on the GPU unless you unload it or cache
        text embeddings.
        <br />
        <br />
        Slow to start (quantization and fusing run on the CPU), then full speed. The only per-step cost is a small
        allocator flush between gradient-accumulation micro-batches, which is there to keep fragmentation from
        causing an OOM. If you need model weights off the GPU during training itself, that is Layer Offloading.
      </>
    ),
    href: '/docs?a=vram',
  },
  'model.layer_offloading': {
    title: (
      <>
        Layer Offloading{' '}
        <span className="text-yellow-500">
          ( <IoFlaskSharp className="inline text-yellow-500" name="Experimental" /> Experimental)
        </span>
      </>
    ),
    description: (
      <>
        This is an experimental feature based on{' '}
        <a className="text-blue-500" href="https://github.com/lodestone-rock/RamTorch" target="_blank">
          RamTorch
        </a>
        . This feature is early and will have many updates and changes, so be aware it may not work consistently from
        one update to the next. It will also only work with certain models.
        <br />
        <br />
        Layer Offloading uses the CPU RAM instead of the GPU ram to hold most of the model weights. This allows training
        a much larger model on a smaller GPU, assuming you have enough CPU RAM. This is slower than training on pure GPU
        RAM, but CPU RAM is cheaper and upgradeable. You will still need GPU RAM to hold the optimizer states and LoRA
        weights, so a larger card is usually still needed.
        <br />
        <br />
        You can also select the percentage of the layers to offload. It is generally best to offload as few as possible
        (close to 0%) for best performance, but you can offload more if you need the memory.
      </>
    ),
    href: '/docs?a=vram',
  },
  'model.qie.match_target_res': {
    title: 'Match Target Res',
    description: (
      <>
        This setting will make the control images match the resolution of the target image. The official inference
        example for Qwen-Image-Edit-2509 feeds the control image is at 1MP resolution, no matter what size you are
        generating. Doing this makes training at lower res difficult because 1MP control images are fed in despite how
        large your target image is. Match Target Res will match the resolution of your target to feed in the control
        images allowing you to use less VRAM when training with smaller resolutions. You can still use different aspect
        ratios, the image will just be resizes to match the amount of pixels in the target image.
      </>
    ),
  },
  'train.diff_output_preservation': {
    title: 'Differential Output Preservation',
    description: (
      <>
        Differential Output Preservation (DOP) is a technique to help preserve class of the trained concept during
        training. For this, you must have a trigger word set to differentiate your concept from its class. For instance,
        You may be training a woman named Alice. Your trigger word may be "Alice". The class is "woman", since Alice is
        a woman. We want to teach the model to remember what it knows about the class "woman" while teaching it what is
        different about Alice. During training, the trainer will make a prediction with your LoRA bypassed and your
        trigger word in the prompt replaced with the class word. Making "photo of Alice" become "photo of woman". This
        prediction is called the prior prediction. Each step, we will do the normal training step, but also do another
        step with this prior prediction and the class prompt in order to teach our LoRA to preserve the knowledge of the
        class. This should not only improve the performance of your trained concept, but also allow you to do things
        like "Alice standing next to a woman" and not make both of the people look like Alice.
      </>
    ),
  },
  'train.blank_prompt_preservation': {
    title: 'Blank Prompt Preservation',
    description: (
      <>
        Blank Prompt Preservation (BPP) is a technique to help preserve the current models knowledge when unprompted.
        This will not only help the model become more flexible, but will also help the quality of your concept during
        inference, especially when a model uses CFG (Classifier Free Guidance) on inference. At each step during
        training, a prior prediction is made with a blank prompt and with the LoRA disabled. This prediction is then
        used as a target on an additional training step with a blank prompt, to preserve the model's knowledge when no
        prompt is given. This helps the model to not overfit to the prompt and retain its generalization capabilities.
        <br />
        <br />
        Concept Slider training replaces the normal diffusion loss, so BPP is applied there as an independent additive
        term with its own multiplier instead of being folded into the slider average. It is logged separately as{' '}
        <strong>loss/preservation</strong>. A blank Anchor Class already preserves the unconditional prompt; enabling
        both simply adds a second, separately weighted copy of that term.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.target_class': {
    title: 'Slider Target Class',
    description: (
      <>
        The base concept whose representation is being adjusted, e.g. <strong>person</strong>. The slider is trained
        to move this concept along the positive/negative axis. Leave it blank to affect everything globally, which is
        more likely to pick up unrelated changes.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.positive_prompt': {
    title: 'Slider Positive Prompt',
    description: (
      <>
        The prompt for the positive end of the slider, e.g. <strong>person who is happy</strong>. This is the concept
        that gets amplified at positive multipliers and inverted at negative ones. Keep it otherwise identical to the
        negative prompt: words that differ in pose, expression or setting become part of the learned direction.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.negative_prompt': {
    title: 'Slider Negative Prompt',
    description: (
      <>
        The prompt for the negative end of the slider, e.g. <strong>person who is sad</strong>. It should be the polar
        opposite of the positive prompt. The difference between the two is the training target, so it defines what the
        slider can and cannot change.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.anchor_class': {
    title: 'Slider Anchor Class',
    description: (
      <>
        An optional prompt whose prediction the slider is penalized for moving. Blank preserves the unconditional
        (empty) prompt, which behaves like Blank Prompt Preservation. Set a specific prompt to hold that concept
        steady, e.g. a character trigger or an attribute you do not want to change. Set it to null in YAML to disable
        the anchor entirely. Anchors slow convergence and can partially oppose the intended change.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.guidance_strength': {
    title: 'Slider Guidance Strength',
    description: (
      <>
        How far the training target extrapolates along the positive-minus-negative direction. Default 3.0; 2.0 is a
        gentler starting point when the prompts are close to the target class. Values that are too high make the
        network overshoot and produce artifacts at moderate inference multipliers.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.anchor_strength': {
    title: 'Slider Anchor Strength',
    description: (
      <>
        Multiplier for the anchor loss. 1.0 is the default and is strong; 0.1 to 0.3 is a better starting range when
        you want to tamp down incidental changes without fighting the slider. The anchor term is averaged into the
        slider loss, so a very strong anchor weakens the effect.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.frozen_chunk_groups': {
    title: 'Slider Frozen Chunk Size',
    description: (
      <>
        How many prompt groups to push through the frozen model per forward. The frozen pass is{' '}
        <strong>4 + 2N</strong> rows per batch item (positive, target class, negative, anchor, plus two per correlated
        trait), and at batch size 1 it is usually the largest allocation in the step. Each group is one image per
        batch item, so lowering this caps the peak without changing the training pass or the math; the UNet forward is
        per-sample, so chunked and batched predictions match. Blank runs every group in one call. Set 1-2 when VRAM is
        tight; the cost is a few percent of step time, not quality.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.correlated_traits': {
    title: 'Slider Correlated Traits',
    description: (
      <>
        Prompt pairs for traits that move with the slider because the base model couples them. Each pair defines a
        direction from its positive minus negative prompt, e.g. <strong>person with raised eyebrows</strong> minus{' '}
        <strong>person with lowered eyebrows</strong>. Before the target is built, the trainer removes the part of the
        slider direction that points along that trait, or pushes along it.
        <br />
        <br />
        This is the training-time equivalent of subtracting a second slider at inference. It costs one extra frozen
        prediction per prompt in the pair, but no extra LoRA pass, and it does not dilute the slider loss the way an
        anchor does. Keep the two prompts identical except for the trait so the direction isolates it.
        <br />
        <br />
        Traits are applied in list order, and each hold is projected out of the already-corrected direction, so the
        order matters when traits are correlated. Put the most strongly coupled trait first. Use the arrows on each
        row to reorder.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.per_dataset_traits': {
    title: 'Slider Per-Dataset Traits',
    description: (
      <>
        Let each dataset choose which correlated traits apply to its images. Off (the default) means every trait is
        measured on every image, which is right when all your images contain every trait. Turn it on for a mixed
        dataset: the trainer only applies a trait on the images whose dataset selects it, and skips its frozen rows
        entirely when no image in the batch carries it. A trait that is not legible in an image produces a noise
        direction, so this is how you keep a wide frame from contributing a meaningless hold.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.decorrelation_mode': {
    title: 'Slider Decorrelation Mode',
    description: (
      <>
        How correlated traits are removed from the slider direction.
        <br />
        <br />
        <strong>Auto</strong> (default) uses <strong>Joint</strong> when every trait is a full hold (strength 1 or
        target 0) and <strong>Iterative</strong> otherwise. <strong>Joint</strong> removes the whole span of trait
        directions in one solve, so order does not matter and overlapping traits cannot re-contaminate each other.
        <strong>Iterative</strong> repeats the per-trait correction until the targets settle. <strong>Sequential</strong>{' '}
        is the original one-pass loop in list order, kept for reproducing older runs.
        <br />
        <br />
        The trainer prints the resolved mode at startup. With Joint, holding two anti-correlated traits no longer
        restores part of the first one, and two positively overlapping traits no longer over-remove. If two traits are
        nearly collinear, no mode can separate them; the calibration block names the pair.
      </>
    ),
    href: '/docs?a=decorrelation',
  },
  'slider.decorrelation_auto_order': {
    title: 'Slider Decorrelation Auto-Order',
    description: (
      <>
        Sort correlated traits by measured coupling before applying the <strong>Iterative</strong> solver, instead of
        using the list order. This removes the need to hand-order traits. It has no effect in <strong>Joint</strong>{' '}
        mode, which ignores order, or in <strong>Sequential</strong> mode, which always uses the list order so it can
        reproduce older runs exactly.
      </>
    ),
    href: '/docs?a=decorrelation',
  },
  'datasets.slider_traits': {
    title: 'Dataset Slider Traits',
    description: (
      <>
        Concept Slider only. The correlated traits that are decorrelated on this dataset&apos;s images. Unset means
        every trait; an empty list means none, which is what you want for pure slider-coverage images that contain
        none of the traits. Only used when <strong>Per-Dataset Traits</strong> is enabled in the Slider section.
        Names must match the trait names exactly; the trainer warns about unknown names at startup.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.correlated_traits.mode': {
    title: 'Slider Correlated Trait Mode',
    description: (
      <>
        <strong>Hold</strong> removes the trait&apos;s component from the slider direction, so the trait stays where the
        base model put it. <strong>Push</strong> adds a signed offset along the trait direction instead. Hold is the
        usual choice for a trait that is dragged along by the slider; push is for deliberately moving the trait the
        other way.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.correlated_traits.strength': {
    title: 'Slider Correlated Trait Strength',
    description: (
      <>
        How much of the correlated component to remove in <strong>Hold</strong> mode: 1.0 removes it completely, 0.5
        removes half, greater than 1 over-removes and pushes the trait the other way, and a negative value amplifies
        the correlation. In <strong>Push</strong> mode it is a signed offset relative to the slider direction&apos;s
        magnitude. The <strong>corr</strong> and <strong>corr_left</strong> log lines show the before and after cosine
        so you can see whether the trait was coupled and whether the term worked. In Auto, Iterative, and Joint, a
        fixed strength is converted once into a target from the uncorrected coupling, so <code>0.5</code> removes half
        of the original coupling even when several traits overlap. This is ignored for a trait that sets{' '}
        <strong>Target Correlation</strong>.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'slider.correlated_traits.target_correlation': {
    title: 'Slider Correlated Trait Target Correlation',
    description: (
      <>
        Instead of guessing <strong>Strength</strong>, ask for a residual coupling and let the trainer solve the
        strength each step so <strong>corr_left</strong> lands on this value. 0 removes the coupled component
        completely, 0.05 leaves 5% of it, and a negative value over-removes and pushes the trait the other way. In{' '}
        <strong>Push</strong> mode it is the resulting cosine. Because the residual is an exact function of the
        strength, this is solved in closed form per batch item; there is no feedback loop, running average, or extra
        model pass. When the coupling is already inside a same-signed target, nothing is removed. The optional{' '}
        <code>strength_range: [min, max]</code> YAML field clamps the solved value (defaults: <code>[0, 2]</code> for
        hold, <code>[-2, 2]</code> for push). The trainer logs <code>slider/strength/&lt;name&gt;</code> with the
        derived strength.
      </>
    ),
    href: '/docs?a=slider-training',
  },
  'train.pool_datasets': {
    title: 'Pool Datasets',
    description: (
      <>
        Off by default. Only useful when you have numerous datasets.
        <br />
        <br />
        Normally every dataset is loaded as its own unit with its own buckets, so each batch is built from a single
        dataset and each dataset keeps its own loader threads. With many datasets this means batches never mix images
        from different folders and the number of loader threads grows with the dataset count.
        <br />
        <br />
        Pooling merges all of your datasets into one shared set of buckets. Images from different folders that land in
        the same bucket are mixed together in the same batch, and only one set of loader threads is used for the whole
        pool. Regularization datasets are pooled separately from your training datasets, never together.
        <br />
        <br />
        Each dataset keeps its own settings (captions, control images, repeats, flips, scale, resolution). Datasets whose
        settings would not collate into one batch (for example a different number of control images, video vs image,
        or different caching) are automatically kept in separate buckets within the pool. All pooled datasets must use
        the same batch size.
      </>
    ),
  },
  'train.optimizer': {
    title: 'Optimizer',
    description: (
      <>
        <code>adamw8bit</code> is the default: AdamW's two moment buffers stored in 8 bits, about 2 bytes per
        trainable parameter instead of 8, with a quality difference that is generally negligible on LoRA.
        <br />
        <br />
        <code>adamw</code> is the reference implementation when you have the VRAM. <code>adafactor</code> is the usual
        choice for full fine-tunes. Prodigy and Prodigy8Bit estimate their own step size, so leave Learning Rate at 1.
        Automagic v3 and v4 adapt a shared learning rate during the run and keep very little state.
        <br />
        <br />
        The full comparison, including learning-rate rules and the values that only exist in the config file, is in
        the optimizer guide.
      </>
    ),
    href: '/docs?a=optimizers',
  },
  'train.ema_config': {
    title: 'EMA (Exponential Moving Average)',
    description: (
      <>
        Keeps a second copy of the trainable weights and saves that instead of the last step. After every optimizer
        step the copy is nudged toward the live weights: <code>shadow = decay * shadow + (1 - decay) * live</code>.
        <br />
        <br />
        The decay is the size of the averaging window: <code>1 / (1 - decay)</code> steps. That window is what makes
        the saved file calmer than the live weights, and it is also what makes the file lag behind by roughly the same
        number of steps. Keep the window around 1% of your total steps — <code>0.99</code> for a 10k step run,
        <code>0.995</code> for 40k.
        <br />
        <br />
        Sampling previews use the EMA too, so what you see during training matches what is saved.
      </>
    ),
    href: '/docs?a=ema',
  },
  'train.do_differential_guidance': {
    title: 'Differential Guidance',
    description: (
      <>
        Differential Guidance will amplify the difference of the model prediction and the target during training to make
        a new target. Differential Guidance Scale will be the multiplier for the difference. This is still experimental,
        but in my tests, it makes the model train faster, and learns details better in every scenario I have tried with
        it.
        <br />
        <br />
        The idea is that normal training inches closer to the target but never actually gets there, because it is
        limited by the learning rate. With differential guidance, we amplify the difference for a new target beyond the
        actual target, this would make the model learn to hit or overshoot the target instead of falling short.
        <br />
        <br />
        <img src="/imgs/diff_guidance.png" alt="Differential Guidance Diagram" className="max-w-full mx-auto" />
      </>
    ),
  },
  'dataset.num_repeats': {
    title: 'Num Repeats',
    description: (
      <>
        Number of Repeats controls how often images from this dataset are sampled relative to the other datasets.
        Whole numbers repeat the file list exactly: a small dataset of 10 images with 10 repeats is sampled as often
        as a 100 image dataset with 1 repeat. Fractional values are also supported: 0.5 samples every image half as
        often, and 1.5 samples every image 50% more often. Fractional weights use a weighted sampler, so all images
        remain eligible and none are dropped. The value must be greater than zero.
        <br />
        <br />
        <strong>Per-resolution repeats</strong> gives each checked resolution its own count. This matters because
        every resolution becomes its own copy of the dataset: with 512, 768 and 1024 checked at 1 repeat each, every
        image is sampled three times per epoch. Use lower values on the smaller resolutions to decide how much of the
        dataset is spent at each size. Turning the toggle back off collapses the list to a single value, keeping the
        highest one so training volume never drops silently.
        <br />
        <br />
        In a YAML config you can pass the list directly instead of using the toggle. The list is paired one-to-one
        with the resolution list, in the same order. For example, resolution <code>{'[512, 768, 1024]'}</code> with
        num_repeats <code>{'[4, 2, 1]'}</code> samples 512 four times, 768 twice, and 1024 once. The list length must
        equal the number of resolutions, and every entry must be greater than zero. Adjust <code>train.steps</code>
        for the added samples per epoch.
      </>
    ),
    href: '/docs?a=dataset-influence',
  },
  'datasets.timestep_weights': {
    title: 'Timestep Weights',
    description: (
      <>
        Optional. A comma-separated list of relative values that biases which timesteps this dataset samples during
        training. For example, <code>{'10, 4, 4, 1, 0'}</code> gives the noisiest fifth of the timestep schedule about
        53% of the samples and never samples the cleanest fifth.
        <br />
        <br />
        The active timestep range is divided into one bucket per value. Bucket 0 is the noisiest end of that range
        (t=1000 for flow-matching when the full range is active), and the last bucket is the cleanest end (t=1). Values
        are relative, not percentages: they are normalized to sum to 1. Use 0 to disable a bucket. Leave this field
        empty to use the normal sampler.
        <br />
        <br />
        This changes sampling frequency only; it does not multiply the loss. It composes with{' '}
        <code>min_denoising_steps</code> / <code>max_denoising_steps</code> and applies per dataset, even when a batch
        mixes samples from multiple datasets.
      </>
    ),
    href: '/docs?a=dataset-influence',
  },
  'dataset.content_or_style': {
    title: 'Timestep Bias',
    description: (
      <>
        Optional per-dataset override of the global Timestep Bias. Leave it on inherit to use the training-wide value.
        <br />
        <br />
        <strong>Balanced</strong> samples timesteps uniformly. <strong>High Noise</strong> cubically favors the noisiest
        end of the schedule, which is where layout and structure are decided. <strong>Low Noise</strong> favors the
        clean end, where fine texture and detail are decided.
        <br />
        <br />
        This is a soft bias, not a cutoff. Combine it with min/max denoising steps when you want a hard range. Fixed-step
        timestep types ignore it. Like the other timestep overrides, it needs batch size 1 or a batch drawn entirely
        from this dataset.
      </>
    ),
    href: '/docs?a=donor-textures',
  },
  'train.audio_loss_multiplier': {
    title: 'Audio Loss Multiplier',
    description: (
      <>
        When training audio and video, sometimes the video loss is so great that it outweights the audio loss, causing
        the audio to become distorted. If you are noticing this happen, you can increase the audio loss multiplier to
        give more weight to the audio loss. You could try something like 2.0, 10.0 etc. Warning, setting this too high
        could overfit and damage the model.
      </>
    ),
  },
  'datasets.auto_frame_count': {
    title: 'Auto Frame Count',
    description: (
      <>
        This will automatically determine the number of frames to use for each video in your dataset instead of relying
        on a fixed num_frames. This allows you to include videos of different lengths in the dataset, and each video
        will be processed without speeding up or slowing down. Be careful about adding long videos into your dataset, as
        they use up more VRAM. This currently will not work with a batch size greater than 1.
      </>
    ),
  },
  'model.model_kwargs.instruction': {
    title: 'LLM Prompt',
    description: (
      <>
        The instruction the model is asked for every training item, as the user turn of the chat. The item's caption
        file is the answer it learns to give. Use the same wording when running the trained LoRA, and it is also what
        samples use when their own prompt is left blank.
      </>
    ),
  },
  'model.model_kwargs.kv_cache': {
    title: 'KV Cache',
    description: (
      <>
        This will enable KV Cache for control images in a model that supports it. LoRAs trained with this on need to
        also be inferenced with it, and vice versa. This does not speed up or slow down training, but on inference, the
        control images only need to be processed once for the entire generation, vs being processed for every step.
        Which leads to a significant speedup on inference.
      </>
    ),
  },
  'train.guidance_loss_target': {
    title: 'Guidance Loss Target',
    description: <>For contrastive guidance loss, this is the target CGF to amplify predictions to.</>,
  },
  'train.timestep_type': {
    title: 'Timestep Type',
    description: (
      <>
        Which noise levels the trainer samples during training.
        <br />
        <br />
        <strong>Linear</strong> spreads timesteps evenly. <strong>Sigmoid</strong> biases them toward the middle of the
        schedule. <strong>Shift</strong> matches the shifted schedules used at inference; <strong>Flux shift</strong>{' '}
        and <strong>Lumina2 shift</strong> are arch-named aliases of it. <strong>Lognorm blend</strong> mixes a
        log-normal and a linear distribution. <strong>Weighted</strong> keeps linear timesteps but reweights the loss
        curve.
        <br />
        <br />
        <strong>One step</strong>, <strong>Two step</strong>, <strong>Four step</strong>, and{' '}
        <strong>Eight step</strong> train only on a fixed set of synthetic timesteps, and <strong>Next sample</strong>{' '}
        trains from the tail of the schedule. These fixed modes ignore the min/max denoising range and timestep
        weights. Lognorm blend and weighted need flow matching; other schedules fall back to linear.
        <br />
        <br />
        A dataset can override this in its Timestep Overrides section; by default it inherits this value. The separate
        Timestep Bias control (Balanced / High Noise / Low Noise) can also be overridden per dataset.
      </>
    ),
  },
  'train.loss_type': {
    title: 'Loss Type',
    description: (
      <>
        How the prediction is compared with the target.
        <br />
        <br />
        <strong>Mean Squared Error</strong> is the default and the most predictable choice.{' '}
        <strong>Mean Absolute Error</strong> is less sensitive to outliers, at the cost of a flatter gradient around
        zero. <strong>Pseudo-Huber</strong> behaves like MSE for small errors and like MAE for large ones, which keeps a
        few badly-fit samples from dominating the step; where that switch happens is controlled by its Delta setting. <strong>Wavelet</strong> computes the loss in the wavelet domain
        so structure and frequency content are weighted separately. <strong>Band-Weighted</strong> is MSE on a
        frequency-filtered residual that down-weights the bands the noise has buried at the current timestep, and
        behaves like plain MSE as t approaches zero. <strong>Stepped Recovery</strong> steps the sample forward on the
        scheduler and reconstructs the original image, which smooths the loss at high noise levels.
        <br />
        <br />
        Wavelet, band-weighted, and stepped recovery need the model to expose a scheduler, so they are intended for
        image and video diffusion models. If in doubt, leave this on Mean Squared Error.
      </>
    ),
  },
  'train.loss_pseudo_huber_delta': {
    title: 'Pseudo-Huber Delta',
    description: (
      <>
        The error size at which Pseudo-Huber stops behaving like MSE and starts behaving like MAE, measured in the
        model's own latent units. Below the delta, errors are squared, so real detail is learned strongly. Above it,
        errors count linearly, so a handful of unlearnable pixels — grain, compression mush, one bad crop — cannot
        dominate the step.
        <br />
        <br />
        <strong>0.01</strong> is the old hardcoded value and is effectively plain MAE: almost every real residual is
        far above it. That is why it can look efficient but converges to something slightly generic.{' '}
        <strong>0.05 – 0.2</strong> is a genuine Huber and the range worth exploring: legitimate fine detail stays
        quadratic while the unlearnable tail is clamped. That tail is the usual cause of crusty, over-etched texture
        after long runs. <strong>Above ~0.5</strong> it approaches plain MSE again.
        <br />
        <br />
        Changing the delta changes the reported loss magnitude, so do not compare it against earlier runs. Avoid
        combining it with SNR weighting (snr_gamma, min_snr_gamma), which was derived for an MSE objective.
      </>
    ),
  },
  'train.loss_pseudo_huber_sigma_scale': {
    title: 'Delta σ-Scaling',
    description: (
      <>
        Multiplies the delta by <strong>(1 + scale × σ)</strong>, where σ is the sample's noise level (0 = clean,
        1 = pure noise). The delta is then small at low noise, clamping the grain tail and keeping detail honest, and
        large at high noise, where the residual is real structure and should be pushed like MSE. This is the
        continuous form of "MSE at high noise, Huber at low noise" — one knob instead of a hard switch at a fixed
        threshold.
        <br />
        <br />
        <strong>0</strong> disables it and leaves the delta fixed. This control is experimental: the right value
        depends on how your residuals actually scale with noise for your model and dataset, so calibrate it against
        measured per-noise-level residual statistics rather than a guessed default. Try 1–2 once you have a delta you
        like.
      </>
    ),
  },
  'train.loss_highpass_bands': {
    title: 'High-Pass Bands',
    description: (
      <>
        Replaces the diffusion loss with MSE on only the finest frequency bands of the error. Coarse structure (layout,
        pose, identity, large shapes) then carries no gradient, so a dataset can teach texture and edge detail without
        teaching content. 0 turns it off and keeps the normal loss.
        <br />
        <br />
        Each band is one octave. <strong>1</strong> keeps only the finest band, which is very narrow;{' '}
        <strong>2</strong> or <strong>3</strong> are the practical choices; <strong>4</strong> is the maximum. It requires
        Loss Type <strong>Mean Squared Error</strong>, because it defines its own residual metric.
        <br />
        <br />
        The reported loss becomes much smaller than a full-band MSE, so do not compare it with earlier runs. The
        per-dataset version is usually the better tool: apply it to a texture/seed dataset and leave the rest of the
        training on the normal loss.
      </>
    ),
  },
  'datasets.loss_type': {
    title: 'Loss Type (dataset)',
    description: (
      <>
        Optional per-dataset override of Loss Type. Leave it empty to inherit the job's value.
        <br />
        <br />
        Use it when two datasets play different roles. Curated training images can stand a quadratic metric, while a
        captionless seed or texture set is mostly unlearnable per-image detail, where a metric that stops growing with
        the error (Pseudo-Huber, or MAE) keeps that tail from steering the step. No timestep or loss multiplier setting
        does the same thing, because neither changes the shape of the gradient.
        <br />
        <br />
        Only <strong>Mean Squared Error</strong>, <strong>Mean Absolute Error</strong> and{' '}
        <strong>Pseudo-Huber</strong> are available here: they are applied per sample, so two datasets in one batch can
        use different metrics without forcing a batch size of 1. Wavelet, band-weighted, stepped recovery and mean flow
        need the whole batch and can only be set on the job.
        <br />
        <br />
        Mixing metric types is not free: the batch loss is averaged, so it weights each sample by its loss value rather
        than by its share of the batch, and Pseudo-Huber with a small Delta is numerically much smaller than MSE. Use
        the dataset's Loss Multiplier to balance them.
      </>
    ),
    href: '/docs?a=donor-textures',
  },
  'datasets.loss_highpass_bands': {
    title: 'High-Pass Bands (dataset)',
    description: (
      <>
        Optional per-dataset override of High-Pass Bands. Leave it empty to inherit the global value; set 0 to keep the
        normal loss for this dataset.
        <br />
        <br />
        This is the intended way to train a captionless texture or seed dataset: pair it with a low repeat count and a
        low-noise timestep range, and the dataset can only contribute fine detail. It is applied per sample, so other
        datasets in the same batch keep their own loss. It also requires Loss Type Mean Squared Error for this dataset.
      </>
    ),
    href: '/docs?a=donor-textures',
  },
  'train.lr_scheduler': {
    title: 'LR Scheduler',
    description: (
      <>
        How the learning rate changes over the run. <strong>Constant</strong> keeps it fixed.{' '}
        <strong>Linear decay</strong> and <strong>Cosine decay</strong> reduce it toward zero across the configured
        Steps, and <strong>Cosine + restarts</strong> repeats that decay with warm restarts.{' '}
        <strong>Constant + warmup</strong> ramps the rate up from zero over the warmup steps instead of starting at full
        strength.
        <br />
        <br />
        The schedule length is taken from Steps automatically. Leave this on Default unless a preset says otherwise.
      </>
    ),
  },
  'train.gradient_accumulation_steps': {
    title: 'Accumulation Steps',
    description: (
      <>
        How many loop iterations share one optimizer step. <code>1</code> steps every iteration, <code>N</code> steps
        every N iterations, and <code>-1</code> accumulates for a whole epoch. This is the low-level counter; the
        Gradient Accumulation field above controls how many batches are grouped into each iteration. Most runs should
        leave this empty (1).
      </>
    ),
  },
  'train.max_grad_norm': {
    title: 'Max Grad Norm',
    description: (
      <>
        Clips the gradient norm before the optimizer step, which keeps a single bad batch from taking a huge step. The
        default is 1.0; lower values are more conservative. It must be greater than zero, since a value of 0 would zero
        the gradients instead of disabling clipping.
      </>
    ),
  },
  'train.reg_consistency_loss': {
    title: 'Regularization Consistency',
    description: (
      <>
        Keeps regularization items from drifting while other losses change the main objective. The current prediction
        is compared with a detached prior prediction, and the result either replaces the reg diffusion loss or is added
        to it. Only items from a dataset marked as regularization are affected.
        <br />
        <br />
        The multiplier scales the term, and the criterion chooses between MSE, Smooth L1, their dead-zone variants (which
        ignore per-item error below the tolerance), and cosine distance.
      </>
    ),
  },
  'train.bad_state_guard': {
    title: 'Bad State Guard',
    description: (
      <>
        Points at a folder of bad-state images (for example over-sharpened, plastic-looking, or otherwise broken
        renders). At the configured probability it swaps one of those images in as the unconditional target and
        penalizes predictions that move toward it. Requires a flow-matching model.
        <br />
        <br />
        <strong>Standard</strong> adds a targeted-flow penalty on every sampled step. <strong>Adaptive repel</strong>{' '}
        first scores whether the prediction is closer to the bad state than to the real target, and only adds extra
        pressure above the trigger threshold. Warmup steps keeps repel off for the first part of the run, and the trigger
        action chooses whether the repel term is added to the base penalty or replaces it.
      </>
    ),
  },
  'train.weight_noise': {
    title: 'LoRA Weight Noise',
    description: (
      <>
        Adds Gaussian noise to the LoRA weights after each optimizer step. <strong>Relative</strong> mode scales sigma by
        the per-parameter RMS, so small and large layers get proportional noise; <strong>Absolute</strong> mode uses sigma
        as-is. Bound norm rescales each parameter back to its pre-noise norm. Log Every writes the noise and weight norms
        to the loss graph at that interval.
        <br />
        <br />
        This is a regularizer, not a loss: it can slow convergence, so keep it off unless a preset recommends it.
      </>
    ),
  },
  'train.augmentation_restoration_loss_weight': {
    title: 'Augmentation Restoration Loss',
    description: (
      <>
        Adds a separate, bounded MSE between the model&apos;s x0 prediction and the unaugmented image. The main
        diffusion loss still targets the augmented image, so this term teaches the model to see through noise, blur,
        and compression instead of reproducing them. It requires at least one dataset with augmentations and only runs
        for flow-matching / x0 models. Geometric transforms are not recommended because they move the image away from
        the clean target. Start with a weight of 0.1–0.5 and max t around 0.5. A per-dataset weight overrides the
        global value; zero disables it for that dataset.
      </>
    ),
  },
  'train.cache_restoration_targets': {
    title: 'Cache Restoration Targets',
    description: (
      <>
        Encodes each dataset&apos;s clean restoration target once and reuses the in-memory latent for every training
        step, instead of running an extra VAE encode each step. This also removes the small step-to-step jitter from
        VAE sampling, so the restoration signal is steadier. It is enabled by default. Datasets using random crop or
        random scale fall back to per-step encoding because their clean target changes on every load; disable caching
        there to avoid the extra warning. The cache is held in memory, so disable it for very large datasets.
      </>
    ),
  },
  'datasets.augmentation_restoration_loss_weight': {
    title: 'Augmentation Restoration Weight (per dataset)',
    description: (
      <>
        Overrides the global augmentation restoration weight for this dataset. Leave empty to inherit the global
        value. Set to 0 to opt this dataset out. The loss only applies to samples that have an unaugmented target, so
        this dataset must also have augmentations enabled.
      </>
    ),
  },
  'datasets.caption_dropout_rate': {
    title: 'Caption Dropout Rate',
    description: (
      <>
        Caption dropout rate is the probability that the caption for an image will be dropped (replaced with a blank
        caption) for any given training step. For example, a value of 0.05 will drop the caption around 5% of the time.
        Dropping captions helps the model learn the concept being trained without relying entirely on the caption, and
        helps preserve the model&apos;s ability to generate without a prompt. If a trigger word is set, the trigger word
        is still used when the caption is dropped, so the model still associates the dropped samples with your trigger
        word. Regularization images, or images without a trigger word, drop to a fully blank caption.
        <br />
        <br />
        Caption dropout also works when caching text embeddings. An additional embedding for the dropout caption (blank,
        or the trigger word alone) is cached to disk alongside the normal one, and it is randomly swapped in at train
        time at this rate.
      </>
    ),
  },
  'config.process[0].caption.caption_prompt': {
    title: 'Caption Prompt',
    description: (
      <>
        The instruction sent to the captioning model for every file. It can contain special tokens that are replaced
        per file before the prompt is sent:
        <br />
        <br />
        <code>&lt;caption.ext&gt;</code> — inserts the text of the file next to the media file that has the same name
        and the given extension. For <code>/data/subfolder/img01.webp</code>, <code>&lt;caption.json&gt;</code> inserts
        the contents of <code>/data/subfolder/img01.json</code> and <code>&lt;caption.txt&gt;</code> inserts{' '}
        <code>img01.txt</code>. The file is inserted as plain text exactly as it is on disk (json included). If the file
        does not exist, the token is replaced with nothing.
        <br />
        <br />
        Example: <code>Rewrite this caption as a single sentence: &lt;caption.txt&gt;</code>
      </>
    ),
  },
  'lossGraph.axisMode': {
    title: 'Loss Graph Y Axis',
    description: (
      <>
        How many Y axes the loss graph draws.
        <br />
        <br />
        <strong>Per series</strong> gives every visible line its own axis. It is exact but unreadable past a handful of
        series, because the axes stack along both sides of the plot.
        <br />
        <br />
        <strong>Shared</strong> puts every line on one axis. This is the only mode that lets you compare a loss with a
        correlation directly, but a large loss range can flatten everything else.
        <br />
        <br />
        <strong>By metric</strong> gives each metric family its own axis: every loss (global, per-dataset, validation)
        shares one, and <code>corr</code>, <code>corr_left</code>, <code>strength</code>, <code>lr</code>, and the guard
        counters each get their own. Lines in a family are comparable; unrelated magnitudes no longer flatten each
        other.
        <br />
        <br />
        The choice is stored per job and per browser, so a phone can keep Shared while a desktop uses By metric.
      </>
    ),
    href: '/docs?a=loss-graph',
  },
};

export const getDoc = (key: string | null | undefined): ConfigDoc | null => {
  if (key && key in docs) {
    return docs[key];
  }
  return null;
};

export default docs;
