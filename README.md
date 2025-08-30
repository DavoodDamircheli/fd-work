Great question 👍

When you create a container with `docker run`, you define its **configuration**:

* volume mounts (`-v ~/projects/fd-work:/work`)
* ports (`-p 8890:8888`)
* working directory (`-w /work`)
* name (`--name firedrake`)

That configuration is **stored with the container**.






### Jupyter lab

```
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NoteboodApp.password='' --NotebookApp.token='' --notebook-dir=/home/firedrake/work
```



So:

* ✅ `docker start -ai firedrake` **will remount `~/projects/fd-work:/work` automatically** (no need to re-specify it).
* ✅ The **port mapping `8890:8888`** is also remembered and stays the same.
* ✅ Working directory `/work` is preserved too.

The only thing `docker start` does **not** do is re-run your original command (like launching `jupyter lab`). It just starts the container in the same state it was stopped.

---

### Example

1. You originally created it with:

   ```bash
   docker run --name firedrake \
     -p 8890:8888 \
     -v ~/projects/fd-work:/work \
     -w /work \
     -it firedrakeproject/firedrake-vanilla-default:latest bash
   ```

2. Later, when you do:

   ```bash
   docker start -ai firedrake
   ```

   * Your host folder `~/projects/fd-work` is still mounted at `/work`.
   * Port `8890` on your host is still forwarded to `8888` in the container.
   * But you’ll just land in the shell (bash) again — you’ll need to run `jupyter lab ...` yourself.

---

👉 If you want `docker start firedrake` to **immediately relaunch JupyterLab without typing inside**, you can change the container’s default command (entrypoint).

Would you like me to show you how to **set the container so JupyterLab auto-starts on `docker start`**, while still keeping your volume and port settings?
----


```bash
pip install --no-cache-dir jupyterlab   # if not present
jupyter lab --ip=0.0.0.0 --no-browser --allow-root --notebook-dir=/home/firedrake/work
```

(Use `--allow-root` since you’re root.)

Open it on your host at the port you mapped (e.g., [http://localhost:8890](http://localhost:8890)).

# Recommended clean setup (start fresh)

The Firedrake team provides images: `firedrake`, `firedrake-vanilla-default`, and `firedrake-vanilla-complex`. For most users, use **`firedrake-vanilla-default`** (complete install, ARCH=default). ([firedrakeproject.org][1])


3. Run it, bind your work folder, and map a free port (8890):

```bash
mkdir -p ~/projects/fd-work
docker run --name firedrake \
  -p 8890:8888 \
  -v ~/projects/fd-work:/work \
  -w /work \
  -it firedrakeproject/firedrake-vanilla-default:latest bash
```

4. Inside the container:

```bash
python3 -c "import firedrake as fd; print('Firedrake OK:', getattr(fd,'__version__','?'))"
pip install --no-cache-dir jupyterlab   # if needed
jupyter lab --ip=0.0.0.0 --no-browser --allow-root --notebook-dir=/work
```

Open [http://localhost:8890](http://localhost:8890) on your host (paste the token from the terminal if shown).

# One-liner: run JupyterLab immediately

Skip the shell and launch JupyterLab right away:

```bash
docker run --name firedrake \
  -p 8890:8888 \
  -v ~/projects/fd-work:/work \
  -w /work \
  --rm firedrakeproject/firedrake-vanilla-default:latest \
  bash -lc "python3 -c 'import firedrake; print(\"Firedrake OK\")' && pip install --no-cache-dir jupyterlab && jupyter lab --ip=0.0.0.0 --no-browser --allow-root --notebook-dir=/work"
```



```bash
useradd -m -s /bin/bash fd
chown -R fd:fd /work
su - fd
# now just: jupyter lab --ip=0.0.0.0 --no-browser --notebook-dir=/work
```

# Why your earlier commands failed

* The image you launched doesn’t have a `/home/firedrake/firedrake` venv nor a `firedrake` user, so `. /home/firedrake/firedrake/bin/activate` and `su - firedrake` failed.
* With the official images you usually **don’t need to activate a venv**—Firedrake is installed in the container’s Python already. ([firedrakeproject.org][1])

If you prefer the “full-fat” image with extra downstream packages, you can use `firedrakeproject/firedrake:latest` on x86\_64; on Apple Silicon use the “vanilla” images. ([firedrakeproject.org][1])

[1]: https://www.firedrakeproject.org/firedrake/install?utm_source=chatgpt.com "Installing Firedrake"
