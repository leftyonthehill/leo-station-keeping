
# Native libraries
from collections import deque

# 3rd party libraries
import numpy as np

# Personal libraries
from simulationParameters import DT_COAST, REVOLUTIONS_TO_AVG
from support_functions import xyz2ric

class RelativeStateTracker:
    """Truth-minus-reference geometry for a single satellite.

    Each satellite under station keeping is propagated twice: a truth
    trajectory (full force model plus thrust) and a reference
    trajectory (gravity only). This class takes both states after
    each propagation step and stores the truth spacecraft's motion
    about the reference in several forms: Cartesian (XYZ), Keplerian
    (COE), the Radial, In-track, Cross-track (RIC) frame, and the
    truth-minus-reference COE differences. Angle differences (RAAN,
    argument of perigee, true anomaly) are wrapped into [-180, 180).

    Rolling buffers sized from the orbital period feed two smoothed
    quantities the controller uses to decide on maneuvers: the RIC
    oscillation amplitude (half peak-to-peak) and the averaged COE
    differences, both over `REVOLUTIONS_TO_AVG` orbits. They are
    computed from the samples stored as collected, so they are
    approximate until the buffers fill.

    When the in-track controller restores a saved state to solve for
    a burn length, `pause_buffer` keeps trial steps out of the
    buffers. Histories are stored only on `dt_coast` multiples and
    are keyed by epoch, so the replay from the restored state
    overwrites any trial entries.

    The class makes no GMAT calls and holds no control logic; it only
    stores and reports geometry.

    Parameters
    ----------
    sma : float
        Semi-major axis of the reference orbit in km. Used to compute
        the orbital period and size the buffers.

    Attributes
    ----------
    steps_per_orbit : int
        Number of `DT_COAST` steps in one orbital period.
    steps_to_average : int
        Number of steps in the RIC amplitude and COE averaging windows.
    xyz_history, coe_history : dict
        Truth Cartesian and Keplerian states, `{key: {epoch: value}}`.
    ric_history : dict
        Truth position and velocity in the reference RIC frame.
    ric_amp_history : dict
        RIC oscillation amplitudes at each unpaused step.
    diff_coe_history, diff_coes_avg : dict
        Instantaneous and averaged truth-minus-reference COE
        differences.
    ric_amp_buffer, diff_coes_buffer : dict of deque
        Rolling windows that feed the amplitudes and averages.
    """

    # Stores the Cartesian history of the truth and reference
    # spacecrafts
    XYZ_KEYS = ["X", "Y", "Z", "X_dot", "Y_dot", "Z_dot"]

    # Stores the Keplerian history of the truth and reference
    # spacecrafts
    COE_KEYS = ["a", "e", "i", "raan", "argp", "f"]

    # Stores the RIC history of the truth spacecraft about the reference
    # spacecraft
    RIC_KEYS = ["R", "I", "C", "R_dot", "I_dot", "C_dot"]

    # Storage of the differences in the orbital elements throughout the
    # scenario
    DIFF_COE_KEYS = ["del_a", "del_e", "del_i", "del_raan", "del_aop", "del_f"]

    def __init__(self, sma: float):
        mu = 398600  # Earth's gravitational parameter in km^3/s^2
        mean_motion = np.sqrt(mu / sma**3)
        period_in_seconds = 2 * np.pi / mean_motion
        self.steps_per_orbit = int(np.ceil(period_in_seconds / DT_COAST))
        self.steps_to_average = int(REVOLUTIONS_TO_AVG * self.steps_per_orbit)

        self.xyz_history = {key: {0.0:0.0}
                            for key in self.XYZ_KEYS}

        self.coe_history = {key: {0.0:0.0}
                            for key in self.COE_KEYS}

        self.ric_history = {key: {0.0:0.0}
                            for key in self.RIC_KEYS}
        self.ric_amp_history = {key: {0.0:0.0}
                                for key in self.RIC_KEYS}
        ric_buffer = deque([], maxlen=self.steps_to_average)
        self.ric_amp_buffer = {key: ric_buffer.copy()
                               for key in self.RIC_KEYS}

        self.diff_coe_history = {key : {0.0:0.0}
                                 for key in self.DIFF_COE_KEYS}
        self.diff_coes_avg = {key : {0.0:0.0}
                              for key in self.DIFF_COE_KEYS}
        coes_buffer = deque([], maxlen=self.steps_to_average)
        self.diff_coes_buffer = {key : coes_buffer.copy()
                                 for key in self.DIFF_COE_KEYS}

    def _update_amplitudes(self, epoch) -> None:
        for i in range(6):
            max_amp = max(self.ric_amp_buffer[self.RIC_KEYS[i]])
            min_amp = min(self.ric_amp_buffer[self.RIC_KEYS[i]])
            amp = abs(max_amp - min_amp) / 2

            self.ric_amp_history[self.RIC_KEYS[i]][epoch] = amp

    def _update_averages(self, epoch) -> None:
        for i in range(6):
            mean = np.mean(self.diff_coes_buffer[self.DIFF_COE_KEYS[i]])
            self.diff_coes_avg[self.DIFF_COE_KEYS[i]][epoch] = mean

    def update(self,
               epoch: float,
               rv_ref: list,
               rv_truth: list,
               coe_ref: list,
               coe_truth: list,
               pause_buffer: bool = False) -> None:
        """Update the spacecraft's state vector histories.

        After each propagation step, this function logs the state
        vector histories and deviations in the following coordinate
        frames:
        - Cartesian (XYZ)
        - Keplerian (COE)
        - Radial, In-track, Cross-track (RIC)
        - RIC oscillation amplitudes (RIC_AMP)
        - Truth-minus-reference COE differences (DIFF_COE)
        - DIFF_COE averages (DIFF_COE_AVG)

        In cases where a prior spacecraft state is restored, such
        as the In-track under/overshoot controller during drag recovery
        maneuvers, data can be easily overwritten as data is collected
        on known time steps (multiples of `dt_coast`). The buffers
        used to populate the RIC oscillation amplitudes and average
        differences in COE are not epoch aligned and need to be
        protected in the event a prior state is restored. Ahead of the
        drag recovery maneuver attempts, use `pause_buffer` to prevent
        the buffers from being filled with incorrect values at
        inappropriate time steps (non-`dt_coast` steps).

        Parameters
        ----------
        epoch : float
            Number of seconds since the scenario started.
        rv_ref : list
            Contains the reference Cartesian state vector.
        rv_truth : list
            Contains the truth Cartesian state vector.
        coe_ref : list
            Contains the reference Keplerian state vector.
        coe_truth : list
            Contains the truth Keplerian state vector.
        pause_buffer : bool, default = False
            Determines if amplitude and difference buffers can be
            updated with new data.
        """

        rv_ric, _ = xyz2ric(rv_ref, rv_truth)
        coe_diff = [coe_truth[i] - coe_ref[i] for i in range(6)]

        # Wrap angle differences into [-180, 180)
        coe_diff[3:] = [(diff + 180.0) % 360.0 - 180. for diff in coe_diff[3:]]

        for i in range(6):
            xyz_key = self.XYZ_KEYS[i]
            coe_key = self.COE_KEYS[i]
            ric_key = self.RIC_KEYS[i]
            diff_coe_key = self.DIFF_COE_KEYS[i]
            self.xyz_history[xyz_key][epoch] = rv_truth[i]
            self.coe_history[coe_key][epoch] = coe_truth[i]
            self.ric_history[ric_key][epoch] = rv_ric[i]
            self.diff_coe_history[diff_coe_key][epoch] = coe_diff[i]

            if not pause_buffer:
                self.ric_amp_buffer[ric_key].append(rv_ric[i])
                self.diff_coes_buffer[diff_coe_key].append(coe_diff[i])

        if not pause_buffer:
            self._update_amplitudes(epoch)
            self._update_averages(epoch)

    def _lookup_dict(self, history: dict, epoch=None) -> dict:
        keys = [*history.keys()]
        if epoch is None:
            return history
        if epoch not in history[keys[0]]:
            raise ValueError(f"Epoch ({epoch} sec) is not a stored time step.")
        return {key: history[key][epoch] for key in keys}

    def get_xyz_state(self, epoch: float | None = None) -> dict:
        """Return the truth Cartesian state vector history.
        
        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the state vector of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return.
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `XYZ_KEYS` as each key value.
        """
        return self._lookup_dict(self.xyz_history, epoch)

    def get_coe_state(self, epoch: float | None = None) -> dict:
        """Return the truth Keplerian state vector history.
        
        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the state vector of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return.
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `COE_KEYS` as each key value.
        """
        return self._lookup_dict(self.coe_history, epoch)

    def get_ric_state(self, epoch: float | None = None) -> dict:
        """Return the RIC frame state vector history.

        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the state vector of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `RIC_KEYS` as each key value.
        """
        return self._lookup_dict(self.ric_history, epoch)

    def get_diff_coe_state(self, epoch: float | None = None) -> dict:
        """Return the history of COE differences.
        
        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the differences of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `DIFF_COE_KEYS` as each key value.
        """
        return self._lookup_dict(self.diff_coe_history, epoch)

    def get_ric_amp(self, epoch: float | None = None) -> dict:
        """Return the history of RIC oscillation amplitudes.
        
        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the differences of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `DIFF_COE_KEYS` as each key value.
        """
        return self._lookup_dict(self.ric_amp_history, epoch)

    def get_diff_coe_avg_state(self, epoch: float | None = None) -> dict:
        """Return the history of average COE differences.
        
        If no epoch is provided, then return the entire history. If an
        epoch is provided, then return the differences of the
        respective time.

        Parameters
        ----------
        epoch : float | None, default = None
            Which time step of information to return
        
        Returns
        -------
        dict
            Requested data is returned in the format `{key: value}`
            with `DIFF_COE_KEYS` as each key value.
        """
        return self._lookup_dict(self.diff_coes_avg, epoch)
