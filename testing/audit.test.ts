import test from 'node:test';
import assert from 'node:assert/strict';
import { auditJobConfig, countIssues } from '../ui/src/app/jobs/new/audit.ts';

const baseConfig = (overrides: any = {}) => {
  const config: any = {
    job: 'extension',
    config: {
      name: 'test',
      process: [
        {
          type: 'diffusion_trainer',
          training_folder: 'output',
          device: 'cuda',
          save: {},
          model: { arch: 'ideogram4', name_or_path: 'x' },
          sample: {},
          logging: {},
          train: {
            batch_size: 1,
            noise_scheduler: 'flowmatch',
            timestep_type: 'sigmoid',
            content_or_style: 'balanced',
            num_train_timesteps: 1000,
            steps: 1000,
            ...(overrides.train || {}),
          },
          datasets: [
            {
              folder_path: '/data/a',
              resolution: [512],
              num_frames: 1,
              ...(overrides.dataset || {}),
            },
          ],
          ...(overrides.process || {}),
        },
      ],
    },
    meta: { name: '[name]', version: '1.0' },
  };
  return config;
};

const arch = { name: 'ideogram4', group: 'image', additionalSections: [] };

test('clean config has no issues', () => {
  assert.deepEqual(auditJobConfig({ config: baseConfig(), arch }), []);
});

test('fixed-step type marks weights as ignored', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { timestep_type: 'two_step' },
      dataset: { timestep_weights: [1, 1] },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('timestep_weights.fixed_steps')));
  assert.ok(issues.some(issue => issue.severity === 'warning'));
});

test('inverted timestep range is an error', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { min_denoising_steps: 800, max_denoising_steps: 200 } }),
    arch,
  });
  const issue = issues.find(item => item.id.includes('timestep_range.inverted'));
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('all-zero weights are an error', () => {
  const issues = auditJobConfig({ config: baseConfig({ dataset: { timestep_weights: [0, 0] } }), arch });
  assert.ok(issues.some(issue => issue.id.includes('timestep_weights.zero') && issue.severity === 'error'));
});

test('aux range with zero weight is flagged unused', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { identity_loss_weight: 0, identity_loss_min_t: 0.2 } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('identity.unused_range') && issue.severity === 'warning'));
});

test('aux weight without global block warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { identity_loss_weight: 0.5 } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('identity.missing_block') && issue.severity === 'warning'));
});

test('loss split without depth is unused', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { loss_split: 'diffusion_depth' } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('loss_split.unused')));
});

test('diffusion_loss_weight is reported as unused', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { diffusion_loss_weight: 1 } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('diffusion_loss_weight.unused')));
});

test('latent perceptual on ideogram4 warns that the arch is unsupported', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { latent_perceptual_loss_weight: 0.1 } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.latent_perceptual.unsupported_arch'));
});

test('latent perceptual on a supported image arch has no arch warning', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { latent_perceptual_loss_weight: 0.1 } }),
    arch: { name: 'flux', group: 'image' },
  });
  assert.ok(!issues.some(issue => issue.id.includes('latent_perceptual.unsupported')));
});

test('latent perceptual on a video arch warns that video is unsupported', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { latent_perceptual_loss_weight: 0.1 } }),
    arch: { name: 'wan21', group: 'video', isVideoModel: true },
  });
  assert.ok(issues.some(issue => issue.id === 'train.latent_perceptual.unsupported_video'));
});

test('dataset depth override with a zero global weight is flagged', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      process: { depth_consistency: { loss_weight: 0 } },
      dataset: { depth_loss_weight: 0.1 },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('depth.global_disabled')));
});

test('dataset depth override is allowed with global preview_only', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      process: { depth_consistency: { loss_weight: 0, preview_only: true } },
      dataset: { depth_loss_weight: 0.1 },
    }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id.includes('depth.global_disabled')));
});

test('loss split is unused when the depth gate is off', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      process: { depth_consistency: { loss_weight: 0 } },
      dataset: { depth_loss_weight: 0.1, loss_split: 'diffusion_depth' },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('loss_split.unused')));
});

test('dataset vae anchor override cannot enable the loss by itself', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      process: { face_id: { vae_anchor_loss_weight: 0 } },
      dataset: { vae_anchor_loss_weight: 0.1 },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('vae_anchor.global_disabled')));
});

test('perceptual_restrict_to_body is reported as unimplemented', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { perceptual_restrict_to_body: true } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('perceptual_restrict_to_body.unsupported')));
});

test('global perceptual_restrict_to_body is reported as unimplemented', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      process: { subject_mask: { enabled: true, perceptual_restrict_to_body: true } },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'global.subject_mask.perceptual_restrict_to_body.unsupported'));
});

test('fractional num repeats is accepted', () => {
  const issues = auditJobConfig({ config: baseConfig({ dataset: { num_repeats: 0.5 } }), arch });
  assert.ok(!issues.some(issue => issue.id.includes('num_repeats.invalid')));
});

test('zero num repeats is an error', () => {
  const issues = auditJobConfig({ config: baseConfig({ dataset: { num_repeats: 0 } }), arch });
  assert.ok(issues.some(issue => issue.id.includes('num_repeats.invalid') && issue.severity === 'error'));
});

test('per-resolution num repeats list is accepted', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { resolution: [512, 768], num_repeats: [4, 2] } }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id.includes('num_repeats')));
});

test('single-entry num repeats list is accepted', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { resolution: [512], num_repeats: [2] } }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id.includes('num_repeats')));
});

test('num repeats list length must match resolutions', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { resolution: [512, 768], num_repeats: [1, 2, 3] } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('num_repeats.mismatch') && issue.severity === 'error'));
});

test('num repeats list entries must be positive', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { resolution: [512, 768], num_repeats: [1, 0] } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id.includes('num_repeats.invalid') && issue.severity === 'error'));
});

test('an empty resolution list is an error', () => {
  // the resolution table toggle makes it easy to untick the last box; the
  // trainer would silently build no dataset from the folder
  const issues = auditJobConfig({ config: baseConfig({ dataset: { resolution: [] } }), arch });
  const issue = issues.find(item => item.id === 'dataset.0.resolution.empty');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('augmentation restoration warns when no dataset has augmentations', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { augmentation_restoration_loss_weight: 0.2 } }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.augmentation_restoration.no_augmentations'));
});

test('augmentation restoration accepts photometric augmentations', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2 },
      dataset: { augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }] },
    }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id.startsWith('train.augmentation_restoration')));
});

test('augmentation restoration warns when paired with geometric transforms', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2 },
      dataset: { augmentations: [{ method: 'Affine', params: { p: 0.3 } }] },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.augmentation_restoration.geometric'));
});

test('augmentation restoration warns when no dataset pairs a weight with augmentations', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2 },
      dataset: {
        augmentation_restoration_loss_weight: 0,
        augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }],
      },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.augmentation_restoration.no_active_pair'));
});

test('augmentation restoration rejects an inverted global range', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: {
        augmentation_restoration_loss_weight: 0.2,
        augmentation_restoration_loss_min_t: 0.8,
        augmentation_restoration_loss_max_t: 0.2,
      },
      dataset: { augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }] },
    }),
    arch,
  });
  assert.ok(
    issues.some(
      issue => issue.id === 'global.train.augmentation_restoration.range_inverted' && issue.severity === 'error',
    ),
  );
});

test('augmentation restoration warns about train_turbo', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2, train_turbo: true },
      dataset: { augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }] },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.augmentation_restoration.train_turbo'));
});

test('augmentation restoration allows a per-dataset override without a global weight', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0 },
      dataset: {
        augmentation_restoration_loss_weight: 0.2,
        augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }],
      },
    }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id === 'dataset.0.augmentation_restoration.global_gate'));
});

test('augmentation restoration warns when caching meets random crop', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2 },
      dataset: {
        augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }],
        random_crop: true,
      },
    }),
    arch,
  });
  assert.ok(issues.some(issue => issue.id === 'train.augmentation_restoration.cache_random_crop'));
});

test('augmentation restoration caching warning is off when caching is disabled', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { augmentation_restoration_loss_weight: 0.2, cache_restoration_targets: false },
      dataset: {
        augmentations: [{ method: 'GaussianBlur', params: { p: 0.3 } }],
        random_crop: true,
      },
    }),
    arch,
  });
  assert.ok(!issues.some(issue => issue.id === 'train.augmentation_restoration.cache_random_crop'));
});

test('bad state guard without a path is an error', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { bad_state_guard: { enabled: true } } }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.bad_state_guard.path.missing');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('bad state guard with a path does not report a missing path', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { bad_state_guard: { enabled: true, path: '/data/bad' } } }),
    arch,
  });
  assert.ok(!issues.some(item => item.id === 'train.bad_state_guard.path.missing'));
});

test('adaptive repel warmup past the run length warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: {
        steps: 500,
        bad_state_guard: { enabled: true, path: '/data/bad', mode: 'adaptive_repel', warmup_steps: 500 },
      },
    }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.bad_state_guard.warmup.too_long'));
});

test('bad state guard probability of zero warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { bad_state_guard: { enabled: true, path: '/data/bad', probability: 0 } } }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.bad_state_guard.probability.zero'));
});

test('reg consistency without a reg dataset warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { reg_consistency_loss: true } }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.reg_consistency.no_reg_dataset'));
});

test('reg consistency with a reg dataset does not warn about datasets', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { reg_consistency_loss: true }, dataset: { is_reg: true } }),
    arch,
  });
  assert.ok(!issues.some(item => item.id === 'train.reg_consistency.no_reg_dataset'));
});

test('unknown reg consistency criterion is an error', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { reg_consistency_loss: true, reg_consistency_loss_type: 'l1' },
      dataset: { is_reg: true },
    }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.reg_consistency.loss_type.invalid');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('reg consistency tolerance outside a dead zone warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { reg_consistency_loss: true, reg_consistency_loss_type: 'mse', reg_consistency_tolerance: 0.1 },
      dataset: { is_reg: true },
    }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.reg_consistency.tolerance.unused'));
});

test('weight noise with a zero sigma warns', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { weight_noise: { enabled: true, sigma: 0 } } }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.weight_noise.sigma.zero'));
});

test('unknown weight noise mode is an error', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { weight_noise: { enabled: true, mode: 'scaled' } } }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.weight_noise.mode.invalid');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('countIssues groups by severity', () => {
  const counts = countIssues([
    { id: 'a', path: '', severity: 'error', section: '', target: '', title: '', message: '' },
    { id: 'b', path: '', severity: 'warning', section: '', target: '', title: '', message: '' },
    { id: 'c', path: '', severity: 'info', section: '', target: '', title: '', message: '' },
  ]);
  assert.deepEqual(counts, { error: 1, warning: 1, info: 1, total: 3 });
});

test('per-dataset timestep bias is accepted', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { content_or_style: 'style' } }),
    arch,
  });
  assert.deepEqual(issues, []);
});

test('unknown per-dataset timestep bias is an error', () => {
  const issues = auditJobConfig({
    config: baseConfig({ dataset: { content_or_style: 'low' } }),
    arch,
  });
  const issue = issues.find(item => item.id.includes('content_or_style.invalid'));
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('per-dataset bias is flagged when fixed steps are used', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { timestep_type: 'two_step' },
      dataset: { content_or_style: 'style' },
    }),
    arch,
  });
  const issue = issues.find(item => item.id.includes('content_or_style.ignored'));
  assert.ok(issue);
  assert.equal(issue?.severity, 'warning');
});

test('per-dataset bias needs a homogeneous batch', () => {
  const config = baseConfig({
    train: { batch_size: 2 },
    dataset: { content_or_style: 'style' },
  });
  config.config.process[0].datasets.push({ folder_path: '/data/b', resolution: [512], num_frames: 1 });
  const issues = auditJobConfig({ config, arch });
  const issue = issues.find(item => item.id.includes('timestep_range.mixed_batch'));
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('high-pass bands is valid with mse', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_highpass_bands: 2 } }),
    arch,
  });
  assert.equal(issues.filter(issue => issue.severity === 'error').length, 0);
  assert.ok(issues.some(issue => issue.id === 'train.loss_highpass_bands.magnitude'));
});

test('high-pass bands requires mse', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_highpass_bands: 2, loss_type: 'mae' } }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.loss_highpass_bands.loss_type');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('high-pass bands range is validated', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_highpass_bands: 9 } }),
    arch,
  });
  assert.ok(issues.some(item => item.id === 'train.loss_highpass_bands.range' && item.severity === 'error'));
});

test('pseudo-huber delta is valid at a real huber value', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_type: 'pseudo_huber', loss_pseudo_huber_delta: 0.1 } }),
    arch,
  });
  assert.equal(issues.filter(issue => issue.severity === 'error').length, 0);
  assert.ok(!issues.some(issue => issue.id.startsWith('train.loss_pseudo_huber_delta')));
});

test('pseudo-huber delta at the old default is flagged as effectively mae', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_type: 'pseudo_huber', loss_pseudo_huber_delta: 0.01 } }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.loss_pseudo_huber_delta.effectively_mae');
  assert.ok(issue);
  assert.equal(issue?.severity, 'info');
});

test('pseudo-huber delta range is validated', () => {
  for (const bad of [0, -0.1, 9]) {
    const issues = auditJobConfig({
      config: baseConfig({ train: { loss_type: 'pseudo_huber', loss_pseudo_huber_delta: bad } }),
      arch,
    });
    assert.ok(
      issues.some(item => item.id === 'train.loss_pseudo_huber_delta.range' && item.severity === 'error'),
      `expected range error for ${bad}`
    );
  }
});

test('pseudo-huber delta is ignored without pseudo-huber loss', () => {
  const issues = auditJobConfig({
    config: baseConfig({ train: { loss_type: 'mse', loss_pseudo_huber_delta: 0.1 } }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.loss_pseudo_huber_delta.ignored');
  assert.ok(issue);
  assert.equal(issue?.severity, 'warning');

  // the default value must not nag when the loss type is something else
  const defaults = auditJobConfig({
    config: baseConfig({ train: { loss_type: 'mse', loss_pseudo_huber_delta: 0.01 } }),
    arch,
  });
  assert.ok(!defaults.some(item => item.id === 'train.loss_pseudo_huber_delta.ignored'));
});

test('delta sigma scaling is validated and reported as unused', () => {
  const negative = auditJobConfig({
    config: baseConfig({
      train: { loss_type: 'pseudo_huber', loss_pseudo_huber_sigma_scale: -1 },
    }),
    arch,
  });
  assert.ok(negative.some(item => item.id === 'train.loss_pseudo_huber_sigma_scale.range'));

  const unused = auditJobConfig({
    config: baseConfig({ train: { loss_type: 'mse', loss_pseudo_huber_sigma_scale: 2 } }),
    arch,
  });
  assert.ok(unused.some(item => item.id === 'train.loss_pseudo_huber_sigma_scale.ignored'));
});

test('per-dataset high-pass bands errors without mse', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { loss_type: 'mae' },
      dataset: { loss_highpass_bands: 2 },
    }),
    arch,
  });
  const issue = issues.find(item => item.id.includes('loss_highpass_bands.loss_type'));
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('per-dataset high-pass bands are applied per sample', () => {
  // No homogeneous-batch rule any more: the trainer slices the residual, so two
  // datasets may use different band counts in the same batch.
  const config = baseConfig({
    train: { batch_size: 2 },
    dataset: { loss_highpass_bands: 2 },
  });
  config.config.process[0].datasets.push({
    folder_path: '/data/b',
    resolution: [512],
    num_frames: 1,
    loss_highpass_bands: 0,
  });
  const issues = auditJobConfig({ config, arch });
  assert.equal(issues.find(item => item.id.includes('mixed_batch')), undefined);
  assert.equal(issues.find(item => item.severity === 'error'), undefined);
});

test('per-dataset loss type accepts the elementwise metrics', () => {
  for (const loss_type of ['mse', 'mae', 'pseudo_huber']) {
    const issues = auditJobConfig({ config: baseConfig({ dataset: { loss_type } }), arch });
    assert.deepEqual(issues, [], `unexpected issues for ${loss_type}`);
  }
});

test('per-dataset loss type rejects batch-level metrics by name', () => {
  for (const loss_type of ['wavelet', 'band', 'stepped', 'mean_flow']) {
    const issues = auditJobConfig({ config: baseConfig({ dataset: { loss_type } }), arch });
    const issue = issues.find(item => item.id === 'dataset.0.loss_type.unsupported');
    assert.ok(issue, `expected unsupported error for ${loss_type}`);
    assert.equal(issue?.severity, 'error');
  }
});

test('per-dataset loss type rejects an unknown value', () => {
  const issues = auditJobConfig({ config: baseConfig({ dataset: { loss_type: 'msee' } }), arch });
  const issue = issues.find(item => item.id === 'dataset.0.loss_type.invalid');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('dataset loss type contradicts inherited high-pass bands', () => {
  // the dataset overrides the metric but inherits the job's bands: the pair has
  // to be checked together or the high-pass loss silently replaces the metric
  const issues = auditJobConfig({
    config: baseConfig({
      train: { loss_highpass_bands: 2 },
      dataset: { loss_type: 'mae' },
    }),
    arch,
  });
  const issue = issues.find(item => item.id === 'dataset.0.loss_highpass_bands.loss_type');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('dataset loss type is rejected on paths that bypass it', () => {
  const viaTarget = auditJobConfig({
    config: baseConfig({
      train: { loss_target: 'unaugmented' },
      dataset: { loss_type: 'mae' },
    }),
    arch,
  });
  assert.ok(viaTarget.some(item => item.id === 'dataset.0.loss_type.bypass'));

  const viaUnconditional = auditJobConfig({
    config: baseConfig({
      dataset: { loss_type: 'mae', unconditional_path: '/data/blank' },
    }),
    arch,
  });
  const issue = viaUnconditional.find(item => item.id === 'dataset.0.loss_type.bypass');
  assert.ok(issue);
  assert.match(String(issue?.message), /Unconditional Path/);
});

test('dataset loss type needs a per-sample global loss type', () => {
  const issues = auditJobConfig({
    config: baseConfig({
      train: { loss_type: 'band' },
      dataset: { loss_type: 'mse' },
    }),
    arch,
  });
  const issue = issues.find(item => item.id === 'train.loss_mixed_types.unsupported_global');
  assert.ok(issue);
  assert.equal(issue?.severity, 'error');
});

test('mixed loss types only warn when one batch can hold both', () => {
  const build = (train: any) => {
    const config = baseConfig({ train, dataset: { loss_type: 'mse' } });
    config.config.process[0].datasets.push({
      folder_path: '/data/b',
      resolution: [512],
      num_frames: 1,
      loss_type: 'pseudo_huber',
    });
    return auditJobConfig({ config, arch });
  };

  // buckets on (default) builds batches inside each dataset, so no mixing
  assert.equal(build({ batch_size: 2 }).find(item => item.id === 'train.loss_mixed_types.magnitude'), undefined);

  const pooled = build({ batch_size: 2, pool_datasets: true });
  const issue = pooled.find(item => item.id === 'train.loss_mixed_types.magnitude');
  assert.ok(issue);
  assert.equal(issue?.severity, 'info');

  // a tiny delta makes the magnitude gap large enough to warn, not just inform
  const tiny = build({ batch_size: 2, pool_datasets: true, loss_pseudo_huber_delta: 0.01 });
  assert.equal(tiny.find(item => item.id === 'train.loss_mixed_types.magnitude')?.severity, 'warning');
});

test('an EMA window past 2% of the run is warned about', () => {
  const withEma = (decay: number, steps: number) =>
    auditJobConfig({
      config: baseConfig({ train: { steps, ema_config: { use_ema: true, ema_decay: decay } } }),
      arch,
    }).find(item => item.id === 'train.ema_config.window');

  // 0.99 averages 100 steps, which is 10% of a 1k run
  const issue = withEma(0.99, 1000);
  assert.ok(issue);
  assert.equal(issue?.severity, 'warning');
  assert.match(issue?.message ?? '', /10%/);
  assert.match(issue?.message ?? '', /0\.99/);

  // the same decay on a 10k run is 1%: inside the band
  assert.equal(withEma(0.99, 10000), undefined);
  // an invalid decay is the form's problem, not the audit's
  assert.equal(withEma(1, 1000), undefined);
  // EMA off means no window at all
  assert.equal(
    auditJobConfig({
      config: baseConfig({ train: { steps: 1000, ema_config: { use_ema: false, ema_decay: 0.99 } } }),
      arch,
    }).find(item => item.id === 'train.ema_config.window'),
    undefined,
  );
});
