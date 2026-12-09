"""
Collect data from HELENA, MISHKA and CASTOR simulation directories created by
the Enchanted-surrogates framework and compressed as hdf5. 

Example
    python -u scripts/enchanted_collect_hdf5_to_hdf5dataset.py \
        --simulation_dirs "/scratch/project_462001429/KARHU/HELENA_EXTENDED" \
        --db_dir db/db_extended

"""
import os
from datetime import datetime
import argparse
from scipy.constants import mu_0
from multiprocessing import Process
import math
import numpy as np
import h5py
import uuid

from scipy.interpolate import interp1d


def interpolate_psi_profile(x_0, y_0, x_1):
    """
    y_0 is the values at positions x_0
    x_0 is the corresponding locations between 0 and 1
    x_1 is the new locations where you want to interpolate y_0
    """

    interpolation_function = interp1d(
        x_0, y_0, kind="linear", fill_value='extrapolate')

    # Use the interpolation function to find y_1 at new x_1 locations
    y_1 = interpolation_function(x_1)

    # y_1 now contains the scaled down values corresponding
    # to the new locations x_1
    return y_1


def hdf5_group_to_dict(group):
    """
    Recursively convert an HDF5 group into a nested Python dictionary.

    Parameters
    ----------
    group : h5py.Group

    Returns
    -------
    dict
        Nested dictionary suitable for constructing a f90nml.Namelist.
    """

    result = {}

    for key, item in group.items():

        if isinstance(item, h5py.Group):
            result[key] = hdf5_group_to_dict(item)

        else:
            value = item[()]

            # Decode bytes
            if isinstance(value, bytes):
                value = value.decode("utf-8")

            # Convert numpy scalars to Python scalars
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except Exception:
                    pass

            # Convert numpy arrays to lists
            if hasattr(value, "tolist"):
                value = value.tolist()

            result[key] = value

    return result


def get_polar_from_rz(r_vals, z_vals, symmetric=False):
    """
    Convert (R, Z) boundary coordinates to polar coordinates (rho, theta)
    relative to the boundary center (r0, z0).

    Handles both symmetric and asymmetric boundaries:

    - If symmetric (self.symmetric=True): input contains only the top half,
        and the function mirrors it to produce a full 0-2π contour.

    - If asymmetric: uses the full input directly.

    Args:
        r_vals (array_like): R (major radius) coordinates of the boundary.
        z_vals (array_like): Z (vertical) coordinates of the boundary.
        symmetric (bool): Whether the boundary is symmetric.

    Returns:
        tuple: (rho, theta) where rho is normalized radius and theta is
        poloidal angle.
    """
    r_vals = np.asarray(r_vals)
    z_vals = np.asarray(z_vals)
    r0 = (max(r_vals) + min(r_vals)) / 2
    ind = r_vals.argmax()
    z0 = 0 if symmetric else z_vals[ind]

    # Minor radius:
    amin = (max(r_vals) - min(r_vals)) / 2

    # Mirror the top half if the plasma is symmetric
    if symmetric:
        # Mirror across the midplane (z0)
        r_mirror = np.copy(r_vals[::-1])
        z_mirror = 2 * z0 - z_vals[::-1]

        # Combine top (input) and mirrored bottom
        r_vals = np.concatenate([r_vals, r_mirror[1:]])  # avoid duplicate at midplane
        z_vals = np.concatenate([z_vals, z_mirror[1:]])

    # Compute normalized radius and poloidal angle
    rho = np.sqrt((r_vals - r0)**2 + (z_vals - z0)**2) / amin
    theta = np.arctan2(z_vals - z0, r_vals - r0)

    # Convert θ range from (-π, π] → [0, 2π)
    theta = np.mod(theta, 2 * np.pi)

    # Sort points by increasing θ to ensure continuous boundary
    # order = np.argsort(theta)
    # return rho[order], theta[order]
    return rho, theta


def get_yped_from_namelist(a0, ysep, d_ped, psi_mid):
    """Get the pedestal density from a HELENA namelist.

    Args:
        namelist (dict): HELENA namelist dictionary.

    Returns:
        float: Pedestal density neped computed from electron density
        profile parameters.
    """
    density_shift = psi_mid - 1.0 + 0.5 * d_ped
    TANH_NORMALIZER_shift = (
        np.tanh(1 - 2 * density_shift/d_ped)
        - np.tanh(-1 - 2 * density_shift/d_ped))
    return a0 * TANH_NORMALIZER_shift + ysep


def read_sample(h_path, KARHU_PSI_GRID, KARHU_THETA_GRID,
                max_teped_kev, max_q_edge):
    """
    Read one simulation hdf5 file and return
    (profiles, scalars, growthrates_mishka, h_id), or None if the file is
    unreadable, incomplete or rejected as unphysical. The file is always
    closed before returning.
    """
    try:
        with h5py.File(h_path, 'r') as input_h5:
            mishka = hdf5_group_to_dict(input_h5['mishka'])

            if len(mishka) == 0:
                print('Skipping ', h_path, ': no mishka entries')
                return None

            all_gr_mishka = np.zeros((len(mishka), 3))
            for idx, key in enumerate(mishka.keys()):
                all_gr_mishka[idx, 0] = int(key[1:])
                all_gr_mishka[idx, 1] = float(
                    mishka.get(key, {}).get("output", {}).get("ew", 0.0)
                )
                all_gr_mishka[idx, 2] = float(
                    mishka.get(key, {}).get("output", {}).get("niter", 0.0))

            growthrates_mishka = {
                "ntor": all_gr_mishka[:, 0].astype(np.int32),
                "gamma2": all_gr_mishka[:, 1].astype(np.float32),
                "iterations": all_gr_mishka[:, 2].astype(np.float32),
            }

            # Unconverged (niter = 20) and NaN growth rates are set to zero
            gamma2 = np.nan_to_num(all_gr_mishka[:, 1], nan=0.0)
            gamma2 = np.where(all_gr_mishka[:, 2] >= 20, 0.0, gamma2)
            idx_max_mishka = np.argmax(gamma2)
            max_gr_mishka = np.sqrt(max(0.0, gamma2[idx_max_mishka]))
            max_gr_ntor_mishka = all_gr_mishka[idx_max_mishka, 0]

            # Load CASTOR growthrates (if exists)
            # if os.path.exists(os.path.join(h_dir, "growthrates_castor.npy")):
            #    all_gr_castor = np.load(os.path.join(h_dir, "growthrates_castor.npy"))
            #    if len(all_gr_castor) > 0:
            #        idx_max_castor = np.argmax(all_gr_castor[:, 1])
            #        max_gr_castor = np.sqrt(np.max((0.0, all_gr_castor[idx_max_castor, 1])))
            #        max_gr_ntor_castor = all_gr_castor[idx_max_castor, 0]
            #    else:
            #        all_gr_castor = np.empty(shape=(0,4))
            #        max_gr_castor = np.nan
            #        max_gr_ntor_castor = np.nan
            # else:
            #    all_gr_castor = np.empty(shape=(0,4))
            #    max_gr_castor = np.nan
            #    max_gr_ntor_castor = np.nan

            # growthrates_castor = {
            #    "ntor": all_gr_castor[:, 0].astype(np.int32),
            #    "gamma2": all_gr_castor[:, 1].astype(np.float32),
            #    "iterations": all_gr_castor[:, 3].astype(np.float32),
            # }

            scals = hdf5_group_to_dict(input_h5['equilibrium'])
            xiab = scals['input']['phys']['xiab']
            arad = scals['input']['phys']['rvac']*scals['input']['phys']['eps']
            eps = scals['input']['phys']['eps']
            bvac = scals['input']['phys']['bvac']
            zeff = scals['input']['phys']['zeff']
            ip = xiab*arad*bvac/(mu_0*1e6)
            rmag = (eps / scals['scalars']["radius"]) * scals['input']['phys']["rvac"]
            bmag = bvac / scals['scalars']["b0"]

            # Profile parameters
            te_sep = scals['input']['phys']['bte']
            te_pedestal_mid = scals['input']['phys']['ddte']
            te_pedestal_width = scals['input']['phys']['ete']
            te_pedestal_pos = scals['input']['phys']['fte']
            te_a0 = scals['input']['phys']['ate']
            te_a1 = scals['input']['phys']['cte']
            te_pedestal_height = get_yped_from_namelist(
                a0=te_a0, ysep=te_sep, d_ped=te_pedestal_width,
                psi_mid=te_pedestal_mid)

            ne_sep = scals['input']['phys']['bde']
            ne_pedestal_mid = scals['input']['phys']['dde']
            ne_pedestal_width = scals['input']['phys']['ede']
            ne_pedestal_pos = scals['input']['phys']['fde']
            ne_a0 = scals['input']['phys']['ade']
            ne_a1 = scals['input']['phys']['cde']
            ne_pedestal_height = get_yped_from_namelist(
                a0=ne_a0, ysep=ne_sep, d_ped=ne_pedestal_width,
                psi_mid=ne_pedestal_mid)

            scalars = {
                "betan": scals['scalars']["betan"],
                "betap": scals['scalars']["betap"],
                "total_current": scals['scalars']["total_current"],
                "radius": scals['scalars']["radius"],
                "eps": eps,
                "b0": scals['scalars']["b0"],
                "bt": bvac,  # ['bt']
                "ip": ip,
                "q_on_axis": scals['profiles']['QS'][0],  # ["q_on_axis"],
                "q_at_boundary": scals['profiles']['QS'][-1],
                "rvac": scals['input']['phys']["rvac"],
                "bvac": bvac,
                "zeff": zeff,
                "rmag": rmag,  # Replacing mag with vac here!!
                "bmag": bmag,
                "mercier_stable": True,
                "ballooning_stable": True,
                "max_gr_mishka": max_gr_mishka,
                "max_gr_ntor_mishka": max_gr_ntor_mishka,
                "max_gr_castor": 0.0,  # Dummy
                "max_gr_ntor_castor": 0.0,  # Dummy
                "te_sep": te_sep,
                "te_pedestal_mid": te_pedestal_mid,
                "te_pedestal_width": te_pedestal_width,
                "te_pedestal_pos": te_pedestal_pos,
                "te_a0": te_a0,
                "te_a1": te_a1,
                "te_pedestal_height": te_pedestal_height,
                "ne_sep": ne_sep,
                "ne_pedestal_mid": ne_pedestal_mid,
                "ne_pedestal_width": ne_pedestal_width,
                "ne_pedestal_pos": ne_pedestal_pos,
                "ne_a0": ne_a0,
                "ne_a1": ne_a1,
                "ne_pedestal_height": ne_pedestal_height,
            }

            # Filter unphysical samples (non-finite values also rejected)
            if not (np.isfinite(te_pedestal_height)
                    and te_pedestal_height <= max_teped_kev):
                print('Skipping ', h_path, ': teped =', te_pedestal_height,
                      'keV >', max_teped_kev)
                return None
            q_edge = scalars["q_at_boundary"]
            if not (np.isfinite(q_edge) and q_edge <= max_q_edge):
                print('Skipping ', h_path, ': q_edge =', q_edge,
                      '>', max_q_edge)
                return None

            met = hdf5_group_to_dict(input_h5['enchanted_metadata'])
            h_id = str(met["h_id"])

            VX = np.array(scals['profiles']['VX'])
            VY = np.array(scals['profiles']['VY'])

            rho, theta = get_polar_from_rz(VX, VY, symmetric=True)
            rho_interp = interpolate_psi_profile(theta, rho, KARHU_THETA_GRID)

            # Load and interpolate profiles
            cs_0 = np.array(scals['profiles']['CS'])
            psi_0 = cs_0**2
            rw_s_0 = np.array(scals['realworld']['S'])
            res_s_0 = np.array(input_h5['equilibrium']['resistivity']['s'])
            profiles = {
                "qs": interpolate_psi_profile(
                    psi_0, np.array(scals['profiles']['QS']), KARHU_PSI_GRID),
                "p0": interpolate_psi_profile(
                    psi_0, np.array(scals['profiles']['P0']), KARHU_PSI_GRID),
                "rbphi": interpolate_psi_profile(
                    psi_0, np.array(scals['profiles']['RBPHI']), KARHU_PSI_GRID),
                # "vxvy": vxvy,
                "boundary_polar": rho_interp,  # np.transpose(np.array([rho, theta])),
                "resistivity": interpolate_psi_profile(
                    res_s_0, np.array(input_h5['equilibrium']['resistivity']['eta_neo']), KARHU_PSI_GRID),
                "ne": interpolate_psi_profile(
                    rw_s_0, np.array(scals['realworld']['ne']), KARHU_PSI_GRID),
                "Te": interpolate_psi_profile(
                    rw_s_0, np.array(scals['realworld']['Te']), KARHU_PSI_GRID),
                "Ti": interpolate_psi_profile(
                    rw_s_0, np.array(scals['realworld']['Ti']), KARHU_PSI_GRID),
                "preal": interpolate_psi_profile(
                    rw_s_0, np.array(scals['realworld']['p']), KARHU_PSI_GRID),
            }
    except Exception as e:
        print('Skipping ', h_path, ' due to exception: ', repr(e))
        return None

    return profiles, scalars, growthrates_mishka, h_id


def create_chunk_file(save_path, KARHU_PSI_GRID, KARHU_THETA_GRID):
    """Create a new output hdf5 file with its groups and the karhu grids."""
    h5f = h5py.File(
        os.path.join(save_path, f'interp_{str(uuid.uuid1())}.h5'), 'w')
    h5f.create_group("profiles")
    h5f.create_group("scalars")
    h5f.create_group("meta")
    karhu = h5f.create_group("karhu")
    h5f.create_group("growthrates_mishka")
    h5f.create_group("growthrates_castor")
    karhu.create_dataset("psin_axis", data=KARHU_PSI_GRID)
    karhu.create_dataset("theta_axis", data=KARHU_THETA_GRID)
    return h5f


def finalize_chunk(h5f, h_ids, h_dirs):
    """Write the meta info of a chunk as string datasets and close the file."""
    try:
        dt = h5py.string_dtype(encoding='utf-8')
        grp_meta = h5f["meta"]
        grp_meta.create_dataset("h_id", data=np.array(h_ids, dtype=dt))
        grp_meta.create_dataset("h_dir", data=np.array(h_dirs, dtype=dt))
    finally:
        h5f.close()


def create_datasets(h5f, profiles, scalars):
    """Create the resizable datasets, using the first sample for shapes."""
    profile_dsets = {}
    scalar_dsets = {}
    mishka_dsets = {}
    castor_dsets = {}

    for name, arr in profiles.items():
        dset = h5f["profiles"].create_dataset(
            name,
            shape=(0,) + arr.shape,
            maxshape=(None,) + arr.shape,
            dtype=arr.dtype,
            chunks=True,
            compression="gzip",
        )
        dset.attrs["description"] = f"{name} profile"
        profile_dsets[name] = dset

    for name, val in scalars.items():
        dset = h5f["scalars"].create_dataset(
            name,
            shape=(0,),
            maxshape=(None,),
            dtype=np.asarray(val).dtype,
            chunks=True,
            compression="gzip",
        )
        dset.attrs["description"] = name
        scalar_dsets[name] = dset

    # Variable length data types for growth rates
    vlen_int = h5py.vlen_dtype(np.int32)
    vlen_float = h5py.vlen_dtype(np.float32)
    for group_name, dsets in (("growthrates_mishka", mishka_dsets),
                              ("growthrates_castor", castor_dsets)):
        for name, dtype in (("ntor", vlen_int),
                            ("gamma2", vlen_float),
                            ("iterations", vlen_int)):
            dset = h5f[group_name].create_dataset(
                name,
                shape=(0,),
                maxshape=(None,),
                dtype=dtype,
                chunks=True,
                compression="gzip",
            )
            dset.attrs["description"] = name
            dsets[name] = dset

    return profile_dsets, scalar_dsets, mishka_dsets, castor_dsets


def get_profiles_from_simhdf5_hdf5(
        H_DIR, SAVE_PATH_FULL_PROFILES, KARHU_PSI_GRID, KARHU_THETA_GRID,
        max_teped_kev=10.0, max_q_edge=10.0, chunk_size=2000):
    """
    Collect profiles, scalars, and growthrates from simulation hdf55
    and store them in a structured HDF5 file.

    Samples with pedestal temperature > max_teped_kev (keV) or
    q at the boundary > max_q_edge are skipped.
    """
    h5f = None
    h_ids = []
    h_dirs = []
    all_dsets = {}

    try:
        for i, h_dir1 in enumerate(H_DIR):
            if i % 100 == 0:
                print(datetime.now(), i)
            if i % chunk_size == 0:
                if h5f is not None:
                    finalize_chunk(h5f, h_ids, h_dirs)
                    h5f = None
                h5f = create_chunk_file(
                    SAVE_PATH_FULL_PROFILES, KARHU_PSI_GRID, KARHU_THETA_GRID)
                h_ids = []
                h_dirs = []
                all_dsets = {}

            sample = read_sample(
                h_dir1, KARHU_PSI_GRID, KARHU_THETA_GRID,
                max_teped_kev, max_q_edge)
            if sample is None:
                continue
            profiles, scalars, growthrates_mishka, h_id = sample

            n_rows = len(h_ids)
            try:
                # Datasets has to be created before writing to them
                if not all_dsets:
                    (profile_dsets, scalar_dsets, mishka_dsets,
                     castor_dsets) = create_datasets(h5f, profiles, scalars)
                    all_dsets = {
                        "profiles": profile_dsets,
                        "scalars": scalar_dsets,
                        "mishka": mishka_dsets,
                        "castor": castor_dsets,
                    }

                for group_key, values in (
                        ("profiles", profiles),
                        ("scalars", scalars),
                        ("mishka", growthrates_mishka)):
                    for name, val in values.items():
                        dset = all_dsets[group_key][name]
                        dset.resize(dset.shape[0] + 1, axis=0)
                        dset[-1] = val

                # Add growthrates to datasets
                # for key, arr in growthrates_castor.items():
                #    dset = castor_dsets[key]
                #    dset.resize(dset.shape[0] + 1, axis=0)
                #    dset[-1] = arr
            except Exception as e:
                # Roll back a partial write so all datasets stay aligned
                print('Skipping ', h_dir1, ' due to write exception: ',
                      repr(e))
                for dsets in all_dsets.values():
                    for dset in dsets.values():
                        if dset.shape[0] > n_rows:
                            dset.resize(n_rows, axis=0)
                continue

            h_ids.append(h_id)
            h_dirs.append(str(h_dir1))
    finally:
        if h5f is not None:
            finalize_chunk(h5f, h_ids, h_dirs)

    return


def main():
    print(f"Start time: {datetime.now()}")

    # Create argument parser
    parser = argparse.ArgumentParser(description="Collect data into npy array data sets.")
    parser.add_argument("--simulation_dirs", nargs='+', default=[])
    parser.add_argument("--db_dir", type=str, help="Path to directory where the final database is saved")
    parser.add_argument("--max_teped_kev", type=float, default=10.0,
                        help="Skip samples with pedestal Te above this (keV)")
    parser.add_argument("--max_q_edge", type=float, default=10.0,
                        help="Skip samples with q at the boundary above this")
    args = parser.parse_args()

    helena_simulation_base_dirs = args.simulation_dirs
    # helena_simulation_base_dirs = [
        # '/dataset/project_2020669/KARHU_data/AUG/data',
        # '/dataset/project_2020669/KARHU_data/DIIID/data',
        # '/dataset/project_2020669/KARHU_data/JET_1H/data',
        # '/dataset/project_2020669/KARHU_data/JET_2H/data',
        # '/dataset/project_2020669/KARHU_data/JET_3H/data',
        # '/dataset/project_2020669/KARHU_data/JET_EXTENDED',
        # '/dataset/project_2020669/KARHU_data/JET_EXTENDED_2',
        # '/dataset/project_2020669/KARHU_data/JET_resistivity/data',
        # '/dataset/project_2020669/KARHU_data/JT60SA/data',
        # "/dataset/project_2020669/KARHU_data/JT60SA/data_20261024",
        # "/dataset/project_2020669/KARHU_data/JT60SA/data_20261026",
        # "/dataset/project_2020669/KARHU_data/JT60SA/data_20261028",
        # '/dataset/project_2020669/KARHU_data/MASTU/data',
        # '/dataset/project_2020669/KARHU_data/MASTU/data_20261024',
        # '/dataset/project_2020669/KARHU_data/TCV/data',
        # ]

    # Interpolation grid # S=sqrt(psi)
    n_profile_points = 128
    # KARHU_PSI_GRID = np.linspace(1e-5, 1.0, n_profile_points) ** (1 / 2)
    # KARHU_PSI_GRID = np.linspace(0.25, 1.0, n_profile_points) ** (1 / 2)  # Starting at 0.5
    # KARHU_PSI_GRID = np.linspace(0.5625, 1.0, n_profile_points) ** (1 / 2)  # Starting at 0.75
    KARHU_PSI_GRID = np.linspace(0.80, 1.0, n_profile_points)
    KARHU_THETA_GRID = np.linspace(1e-5, 2*np.pi, n_profile_points)

    # Setup directory
    DB_DIR = args.db_dir
    os.makedirs(DB_DIR, exist_ok=True)
    SAVE_PATH_FULL_PROFILES = os.path.join(DB_DIR)

    # Loop through run directory and collect the postprocessed .npy profiles
    helena_directories = []
    for h_dir in helena_simulation_base_dirs:
        helena_directories = (
            helena_directories
            + sorted([f.path for f in os.scandir(h_dir)])  # No checking what kind of file it is.
        )
    print(
        "Number of HELENA directories in processing:",
        len(helena_directories))

    # Fetch and save data
    length = len(helena_directories)
    size = 3000
    number = math.ceil(length/size)
    print(f"Splitting into {number} processes.")
    # pool = Pool(processes=8) 
    #    results = []
    processes = []
    for i in range(number - 1):
        processes.append(
            Process(
                target=get_profiles_from_simhdf5_hdf5,
                args=(
                    helena_directories[i*size:(i+1)*size],
                    SAVE_PATH_FULL_PROFILES,
                    KARHU_PSI_GRID,
                    KARHU_THETA_GRID,
                    args.max_teped_kev,
                    args.max_q_edge)))
        processes[-1].start()

    processes.append(
        Process(
            target=get_profiles_from_simhdf5_hdf5,
            args=(
                helena_directories[(number-1)*size:],
                SAVE_PATH_FULL_PROFILES,
                KARHU_PSI_GRID,
                KARHU_THETA_GRID,
                args.max_teped_kev,
                args.max_q_edge)))
    processes[-1].start()
    for p in processes:
        if p is None:
            continue
        else:
            p.join()

    # get_profiles_from_simhdf5_hdf5(helena_directories[(number-1)*1000:], SAVE_PATH_FULL_PROFILES)
    #        results.append(pool.apply_async(get_profiles_from_simhdf5_hdf5, args=(helena_directories[i*1000:(i+1)*1000], SAVE_PATH_FULL_PROFILES)))
    #     results.append(pool.apply_async(get_profiles_from_simhdf5_hdf5, args=(helena_directories[(number-1)*1000:], SAVE_PATH_FULL_PROFILES)))
    # for result in tqdm.tqdm(results):
    #    result.wait()
    print(f"End time: {datetime.now()}")


if __name__ == "__main__":
    main()
