#!/usr/bin/env bash
# Builds Gmsh's Python module for Linux aarch64, for which PyPI has no wheel:  gmsh_linux_aarch64.sh <work folder>
#
# Gmsh with OpenCASCADE linked into it, like the wheels of the other platforms, and nothing beyond the C and C++ runtime
# of the system: gmsh.py and libgmsh.so go into the site-packages of the "python" on PATH.  <work folder>/out holds the
# two files; when they are there already (a CI cache) nothing is built.  Both sources are pinned.
set -euo pipefail
GMSH=4.15.2                       # the version that requirements.txt allows on the other platforms
GMSH_SHA256=be3f66f225d27ba9fa014f07e83169285da8a051b0e8ab7103d88066b39bdd3e
OCCT_TAG=V7_8_1
OCCT_COMMIT=bd2a789f15235755ce4d1a3b07379a2e062fdc2e

mkdir -p "$1"; work=$(cd "$1" && pwd)
out=$work/out
if [ ! -f "$out/gmsh.py" ]; then
  git clone --quiet --depth 1 --branch "$OCCT_TAG" https://github.com/Open-Cascade-SAS/OCCT.git "$work/occt"
  [ "$(git -C "$work/occt" rev-parse HEAD)" = "$OCCT_COMMIT" ] || { echo "OCCT $OCCT_TAG is not commit $OCCT_COMMIT"; exit 1; }
  cmake -S "$work/occt" -B "$work/occt-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$work/occt-install" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_LIBRARY_TYPE=Static -DBUILD_MODULE_Draw=OFF \
    -DBUILD_MODULE_Visualization=OFF -DBUILD_MODULE_ApplicationFramework=OFF -DBUILD_MODULE_DETools=OFF -DBUILD_DOC_Overview=OFF \
    -DUSE_FREETYPE=OFF -DUSE_TK=OFF -DUSE_TBB=OFF -DUSE_OPENGL=OFF -DUSE_XLIB=OFF
  cmake --build "$work/occt-build" -j "$(nproc)"
  cmake --install "$work/occt-build" > /dev/null

  curl -fsSL --retry 3 -o "$work/gmsh.tgz" "https://gmsh.info/src/gmsh-$GMSH-source.tgz"
  echo "$GMSH_SHA256  $work/gmsh.tgz" | sha256sum -c -
  tar xzf "$work/gmsh.tgz" -C "$work"
  cmake -S "$work/gmsh-$GMSH-source" -B "$work/gmsh-build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$work/gmsh-install" -DCMAKE_PREFIX_PATH="$work/occt-install" -DCMAKE_INSTALL_LIBDIR=lib \
    -DENABLE_BUILD_DYNAMIC=ON -DENABLE_OS_SPECIFIC_INSTALL=OFF -DGMSH_RELEASE=1 -DENABLE_OCC=ON -DENABLE_FLTK=OFF \
    -DENABLE_BLAS_LAPACK=OFF -DENABLE_EIGEN=ON -DENABLE_PETSC=OFF -DENABLE_SLEPC=OFF -DENABLE_MED=OFF \
    -DENABLE_CGNS=OFF -DENABLE_CAIRO=OFF -DENABLE_GMP=OFF -DENABLE_MPEG_ENCODE=OFF
  cmake --build "$work/gmsh-build" -j "$(nproc)" --target shared
  mkdir -p "$out"
  # the library under the name gmsh.py asks for, then gmsh.py last: its presence means the folder is complete
  cp -L "$work/gmsh-build/libgmsh.so.${GMSH%.*}" "$out/"
  strip --strip-unneeded "$out/libgmsh.so.${GMSH%.*}"
  cp "$work/gmsh-$GMSH-source/api/gmsh.py" "$out/"
fi

# self-contained: the library may need the C and C++ runtime only, and OpenCASCADE must be inside it
needs=$(ldd "$out/libgmsh.so.${GMSH%.*}")
echo "$needs"
other=$(echo "$needs" | awk '{print $1}' | grep -Ev '^(linux-vdso|/lib/ld-linux-aarch64\.so|libc|libm|libdl|libpthread|librt|libstdc\+\+|libgcc_s|libgomp)\.' || true)
[ -z "$other" ] || { echo "libgmsh needs more than the runtime: $other"; exit 1; }

site=$(python -c "import sysconfig; print(sysconfig.get_path('platlib'))")
cp "$out/gmsh.py" "$out/libgmsh.so.${GMSH%.*}" "$site/"
python - <<'EOF'
import gmsh
gmsh.initialize()
gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)                  # OpenCASCADE is there
gmsh.model.occ.synchronize()
gmsh.model.mesh.generate(3)
assert len(gmsh.model.mesh.getNodes()[0]) > 8
print(gmsh.option.getString("General.Version"), gmsh.option.getString("General.BuildOptions"), gmsh.libpath)
gmsh.finalize()
EOF
