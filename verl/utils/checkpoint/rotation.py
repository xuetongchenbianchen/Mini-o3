"""Publish and rotate full FSDP checkpoints in a shared run directory."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil


class CheckpointRotation:
    def __init__(self, root, world_size, keep, use_critic=False):
        if world_size < 1 or keep < 1:
            raise ValueError('Checkpoint rotation needs at least one rank and one retained checkpoint')
        self.root = Path(root)
        self.world_size = world_size
        self.keep = keep
        self.roles = ('actor', 'critic') if use_critic else ('actor',)
        self.pending = self.root / '.pending'
        self.tracker = self.root / 'latest_checkpointed_iteration.txt'

    @contextmanager
    def open(self, recipe, *, allow_existing=True, legacy_recipe=None):
        import fcntl

        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / '.training.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Another training attempt is using {self.root}') from error

            if not allow_existing and any(self._complete_checkpoints()):
                raise FileExistsError(f'{self.root} already contains a complete checkpoint. '
                                      'Set trainer.resume_mode=auto to resume training.')

            signature = self._recipe_signature(recipe)
            recipe_path = self.root / 'training-config.sha256'
            if recipe_path.exists():
                saved_signature = recipe_path.read_text().strip()
                if (saved_signature != signature
                        and (legacy_recipe is None or saved_signature != self._recipe_signature(legacy_recipe))):
                    raise ValueError(f'Training parameters differ from the checkpoints in {self.root}')
            else:
                self._write_marker(recipe_path, signature)

            # Storage left by an interrupted save or rotation is never used for resume.
            if self.pending.exists():
                shutil.rmtree(self.pending)
            self.pending.mkdir()
            self._rotate()
            yield

    def staging_path(self, step):
        path = self.pending / f'global_step_{step}'
        path.mkdir()
        return path

    def publish(self, staged):
        if not self._is_complete(staged):
            raise RuntimeError(f'Incomplete checkpoint at {staged}')
        # The public step directory only appears once every rank and data.pt have been saved.
        staged.rename(self.root / staged.name)
        self._rotate()

    def _is_complete(self, checkpoint):
        files = [checkpoint / 'data.pt']
        files.extend(checkpoint / role / f'{kind}_world_size_{self.world_size}_rank_{rank}.pt'
                     for role in self.roles for rank in range(self.world_size)
                     for kind in ('model', 'optim', 'extra_state'))
        return all(path.is_file() and path.stat().st_size > 0 for path in files)

    def _complete_checkpoints(self):
        for path in self.root.iterdir():
            match = re.fullmatch(r'global_step_([1-9][0-9]*)', path.name)
            if match and not path.is_symlink() and path.is_dir() and self._is_complete(path):
                yield int(match[1]), path

    def _rotate(self):
        checkpoints = sorted(self._complete_checkpoints())
        if checkpoints:
            self._write_marker(self.tracker, str(checkpoints[-1][0]))
        else:
            self.tracker.unlink(missing_ok=True)

        for step, path in checkpoints[:-self.keep]:
            retired = path.rename(self.pending / path.name)
            shutil.rmtree(retired)
            print(f'Removed checkpoint at step {step}: {path}', flush=True)

    @staticmethod
    def _recipe_signature(recipe):
        return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _write_marker(path, value):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(value + '\n')
        temporary.replace(path)
