"""
:copyright: Copyright 2013 - now, see AUTHORS.
:license: GPLv2, see LICENSE for details.
"""

from ANNarchy.core.Neuron import Neuron
from ANNarchy.core.Utils import convert_ms_to_steps, convert_steps_to_ms
from ANNarchy.intern import Messages
from ANNarchy.intern.ConfigManagement import ConfigManager
from ANNarchy.intern.SpecificPopulation import SpecificPopulation


class SpikeSourceArray(SpecificPopulation):
    """
    Spike source generating spikes at the times given in the `spike_times` array.

    Depending on the initial array provided, the population will have one or several neurons, but the geometry can only be one-dimensional. Pass the spike times as a keyword argument (`spike_times=...`), as the first positional argument is `geometry`. If the spike times are not known yet when the population is created, it can be created with only its `geometry` (the number of neurons); the spike times must then be provided with `update()` before `compile()`.

    The spike times can later be replaced with the `update()` method, but the number of neurons must stay the same. A direct assignment such as `inp.spike_times = ...` is not possible.

    The spike times refer to the internal clock of the population. This clock starts at 0 with `compile()` and runs with the simulation, so without `period` the spike times are times of the simulation (like `net.time`). With `period`, the clock starts again at 0 at the beginning of each period, so the spike times are times within the period. `update()` never restarts the clock.
    The ``reset()`` method of a ``SpikeSourceArray`` restores the spike times it had directly after `compile()` and restarts its internal clock, so the spike times become relative to the time of that call. ``clear()`` also restarts the internal clock, but keeps the current spike times.
    You can then repeat a stimulation many times.

    ```python
    # 2 neurons firing at 100Hz with a 1 ms delay
    times = [
        [ 10, 20, 30, 40],
        [ 11, 21, 31, 41]
    ]
    inp = net.create(ann.SpikeSourceArray(spike_times=times))

    net.compile()

    # Spikes at 10/11, 20/21, etc
    net.simulate(50)

    # Reset the internal time of the SpikeSourceArray
    inp.reset()

    # Spikes at 60/61, 70/71, etc
    net.simulate(50)
    ```

    Such a looping over inputs can be realised using the `period` argument, which restarts the internal clock every `period` milliseconds while the spike times stay the same:

    ```python
    inp = net.create(ann.SpikeSourceArray(spike_times=times, period=50))

    net.compile()

    # Spikes at 10/11, 20/21, etc. and
    # Spikes at 60/61, 70/71, etc.
    net.simulate(100)
    ```

    `update()` has no `reset` argument and does not shift the new spike times: they refer to the running clock like the old ones, and spike times that the clock has already passed are skipped. To emit spikes at given delays from now, add the current time of the network, `net.time` (in ms), to these delays:

    ```python
    inp = net.create(ann.SpikeSourceArray(spike_times=times))

    net.compile()

    # Spikes at 10/11, 20/21, etc
    net.simulate(50)

    # New spikes 10/11 and 30/31 ms from now, i.e. at 60/61 and 80/81
    inp.update(spike_times=[
        [net.time + 10, net.time + 30],
        [net.time + 11, net.time + 31]
    ])
    net.simulate(50)
    ```

    This only works while the clock of the population runs with `net.time`: not with `period`, and not after ``reset()`` or ``clear()`` of the population alone.

    :param geometry: number of neurons (an integer). If omitted, it is derived from `spike_times`. If only `geometry` is given, the spike times must be provided with `update()` before `compile()`.
    :param spike_times: a list of times at which a spike should be emitted if the population should have only 1 neuron, a list of lists otherwise. Times are defined in milliseconds, and will be rounded to the closest multiple of the discretization time step dt.
    :param period: time (in ms) after which the spike times are repeated, allowing cycling over the inputs. By default, no cycling is used (-1.).
    :param name: optional name for the population.
    """

    def __init__(
        self,
        geometry: int|None=None,
        spike_times: list[list[float]]|list[float]|None=None,
        period: float=-1,
        name: str|None=None,
        copied: bool=False,
        net_id: int=0
    ):
        # Sanity checks
        if geometry is None and spike_times is None:
            Messages.error("SpikeSourcArray: either `geometry` or `spike_times` must be set.")

        if spike_times is not None and not isinstance(spike_times, list):
            Messages.error("In a SpikeSourceArray, spike_times must be a Python list.")

        if geometry is not None:
            if not isinstance(geometry, int):
                Messages.error("SpikeSourceArray: the population is expected to be 1-dimensional.")

            if spike_times is not None:
                if len(spike_times) != geometry:
                    Messages.error("SpikeSourceArray: the length of spike_times must match the geometry.")

        # extract geometry from the provided list following a simple rule:
        # - [[float]]: several neurons
        # - [float]:   single neuron
        if geometry is None:
            if isinstance(spike_times[0], list):
                geometry = len(spike_times)
            else:
                geometry = 1
                spike_times = [spike_times]

        # Create a fake neuron just to be sure the description has the correct parameters
        neuron = Neuron(
            parameters="",
            equations="",
            spike="t==0",
            reset="",
            name="Spike source",
            description="Spike source array.",
        )

        # Register Population
        super().__init__(
            geometry=geometry, neuron=neuron, name=name, copied=copied, net_id=net_id
        )

        self.init["spike_times"] = spike_times
        self.init["period"] = period

    #
    # Special properties
    #

    @property
    def period(self):
        """ Repetition interval (in ms) for the events stored in `spike_times`. """
        if self.initialized:
            return convert_steps_to_ms(self.cyInstance.period, self.net_id)
        else:
            return self.init["period"]

    @period.setter
    def period(self, value):
        raise Messages.NoDirectAssignment("SpikeSourceArray: `period` can only be set during construction or via update()")

    @property
    def spike_times(self):
        """ A list of spike emission times (in ms) for each neuron. """
        if self.initialized:
            return [
                [convert_steps_to_ms(step, self.net_id) for step in neur]
                for neur in self.cyInstance.spike_times
            ]
        else:
            return self.init["spike_times"]

    @spike_times.setter
    def spike_times(self, value):
        raise Messages.NoDirectAssignment("SpikeSourceArray: `spike_times` can only be set during construction or via update()")

    #
    # User-interface
    #

    def update(
        self,
        spike_times: list[list[float]]|None=None,
        period: float|None=None,
        reset: bool = True
    ) -> None:
        """
        Reconfigure `spike_times`, `period` or both after construction of the object. Arguments that are not provided (None) keep their current value.

        There is no `reset` argument: `update()` never restarts the internal clock of the population, and the new spike times are not shifted. Like the old ones, they refer to this clock, which starts at 0 with `compile()`, again at the beginning of each period (with `period`), and with `reset()` or `clear()`; spike times that the clock has already passed are skipped. To emit spikes at given delays from now, add the current time of the network:

        ```python
        inp.update(spike_times=[[net.time + 10., net.time + 30.]])
        ```

        This only works while the clock of the population runs with `net.time`: not with `period`, and not after `reset()` or `clear()` of the population alone.

        :param spike_times: a list of times at which a spike should be emitted if the population should have only 1 neuron, a list of lists otherwise. Times are defined in milliseconds, and will be rounded to the closest multiple of the discretization time step dt. The number of neurons must stay the same.
        :param period: time (in ms) after which the spike times are repeated, allowing cycling over the inputs. -1 stops the repetition.
        :param reset: whether to reset the internal timers before updating. If True the simulation will continue with the first elements provided by rates/schedule. If False, the simulation will continue with values of the provided rates/schedule at the position of the current internal timers. Default: True.
        """
        if spike_times is not None:
            if not isinstance(spike_times[0], list):  # several neurons
                spike_times = [spike_times]

            if len(spike_times) != self.size:
                Messages.error(
                    "SpikeSourceArray: the size of the spike_times attribute must match the number of neurons in the population. Pad with `[]` if necessary."
                )

            # Update C++ core
            if self.initialized:
                self.cyInstance.spike_times = self._sort_spikes(spike_times=spike_times)
                self.cyInstance.recompute_spike_times(reset)
            else:
                self.init["spike_times"] = spike_times

        if period is not None:
            # Update C++ core
            if self.initialized:
                self.cyInstance.period = convert_ms_to_steps(period, net_id=self.net_id)
            else:
                self.init["period"] = period

    def reset(self, attributes: list|None = None) -> None:
        """
        Resets all parameters and variables of the population to the value they had before the call to `net.compile()`.

        :param attributes: list of attributes (parameter or variable) which should be reinitialized. Default: all attributes.

        Implementation note:

            Overload `Population.reset` as we need to set spike_times/period from hand.
        """
        # reset spike_times to last known state
        self.cyInstance.spike_times = self._sort_spikes(spike_times=self.init["spike_times"])
        self.cyInstance.recompute_spike_times(True)

        # reset period to last known state
        self.cyInstance.period = convert_ms_to_steps(self.init["period"], net_id=self.net_id)

        # reset other properties
        super().reset(attributes)

    #
    # Internal API
    #

    def _copy(self, net_id=None):
        "Returns a copy of the population when creating networks."
        return SpikeSourceArray(
            geometry=self.geometry[0],  # tuple->int
            spike_times=self.spike_times,
            period=self.period,
            name=self.name,
            copied=True,
            net_id=self.net_id if net_id is None else net_id,
        )

    def _sort_spikes(self, spike_times):
        "Sort, unify the spikes and transform them into steps."
        return [
            sorted(
                set(
                    [
                        convert_ms_to_steps(t, self.net_id)
                        for t in neur_times
                    ]
                )
            )
            for neur_times in spike_times
        ]

    def _instantiate(self, module):
        """
        Initializes the nanobind wrapper.
        """
        # Sanity check
        if self.init["spike_times"] is None:
            Messages.error("SpikeSourceArray: `spike_times` must be initialized either during construction or by calling `update`.")

        self.cyInstance = getattr(module, self.class_name + "_wrapper")(
            self.size, self.max_delay
        )
        self.cyInstance.spike_times = self._sort_spikes(self.init["spike_times"])
        self.cyInstance.period = convert_ms_to_steps(self.init["period"], self.net_id)
        # Note: recompute_spike_times is called automatically in init_population

    #
    # Code generation
    #

    def _generate(self):
        # Add possible targets
        for target in self.targets:
            tpl = {
                "name": "g_%(target)s" % {"target": target},
                "locality": "local",
                "eq": "",
                "bounds": {},
                "flags": [],
                "ctype": ConfigManager()._cpp_float_dtype(net_id=self.net_id),
                "init": 0.0,
                "transformed_eq": "",
                "pre_loop": {},
                "cpp": "",
                "switch": "",
                "untouched": {},
                "method": "exponential",
                "dependencies": [],
            }
            self.neuron_type.description["variables"].append(tpl)
            self.neuron_type.description["local"].append("g_" + target)

        # Attributes are the same for all paradigms, as we
        # perform the computation for CUDA on host-side
        self._specific_template["declare_additional"] = """
    // Custom local parameter spike_times
    std::vector< std::vector< long int > > spike_times ;
    std::vector< long int >  next_spike ;
    std::vector< int > idx_next_spike;
    long int _t;
    // Period cycling of inputs
    long int period;

    // Recompute the spike times
    void recompute_spike_times(bool reset) {
        if (reset)
            _t = 0;

        std::fill(next_spike.begin(), next_spike.end(), -10000);
        std::fill(idx_next_spike.begin(), idx_next_spike.end(), 0);

        for(int i=0; i< size; i++) {
            if(!spike_times[i].empty()){
                int idx = 0;
                // Find the first spike time which is not in the past
                while(spike_times[i][idx] < _t) {
                    idx++;
                }
                // Set the next spike
                if(idx < spike_times[i].size()) {
                    next_spike[i] = spike_times[i][idx];
                    idx_next_spike[i] = idx;
                }else{
                    next_spike[i] = -10000;
                }
            }
        }
    }
"""

        self._specific_template["init_additional"] = """
        _t = 0;
        next_spike = std::vector<long int>(size, -10000);
        idx_next_spike = std::vector<int>(size, 0);
        this->recompute_spike_times(true);
"""

        self._specific_template["reset_additional"] = """
        _t = 0;
        this->recompute_spike_times(true);
"""

        self._specific_template["test_spike_cond"] = ""

        # The nanobind wrapper is the same for all paradigms.
        self._specific_template["wrapper"] = f"""
    // SpikeSourceArray pop{self.id}
    nanobind::class_<PopStruct{self.id}>(m, "pop{self.id}_wrapper")
        // Constructor
        .def(nanobind::init<int, int>())

        // Common attributes
        .def_rw("size", &PopStruct{self.id}::size)
        .def_rw("spike_times", &PopStruct{self.id}::spike_times)
        .def_rw("period", &PopStruct{self.id}::period)
        .def_rw("max_delay", &PopStruct{self.id}::max_delay)
        .def_rw("r", &PopStruct{self.id}::r)
        // needs to be called after changing spike_times
        .def("recompute_spike_times", &PopStruct{self.id}::recompute_spike_times)

        // Other methods
		.def("compute_firing_rate", &PopStruct{self.id}::compute_firing_rate)

        .def("activate", &PopStruct{self.id}::set_active)
        .def("reset", &PopStruct{self.id}::reset)
        .def("size_in_bytes", &PopStruct{self.id}::size_in_bytes)
        .def("clear", &PopStruct{self.id}::clear);
        """

        # will call _generate_st, _generate_omp, generate_cuda
        # dependent on the paradigm
        return super()._generate()

    def _generate_st(self):
        """
        Code generation for single-thread.
        """
        self._specific_template["update_variables"] = """
        if (_active) {
            spiked.clear();
            for (int i = 0; i < size; i++) {
                // Emit spike
                if (_t == next_spike[i] ) {
                    last_spike[i] = t;
                    idx_next_spike[i]++ ;
                    if(idx_next_spike[i] < spike_times[i].size()){
                        next_spike[i] = spike_times[i][idx_next_spike[i]];
                    }
                    spiked.push_back(i);
                }
            }

            if ( (period >= 0) && (_t == period-1) ) {
                _t = -1;
                recompute_spike_times(false);   // don't reset _t
            }

            // advance to next time step
            _t++;
        }
"""

    def _generate_omp(self):
        """
        Code generation for openMP paradigm.
        """
        self._specific_template["update_variables"] = """
        if (_active) {
            #pragma omp single
            {
                spiked.clear();
            }

            #pragma omp for
            for(int i = 0; i < size; i++){
                // Emit spike
                if( _t == next_spike[i] ){
                    last_spike[i] = t;
                    idx_next_spike[i]++ ;
                    if(idx_next_spike[i] < spike_times[i].size()){
                        next_spike[i] = spike_times[i][idx_next_spike[i]];
                    }

                    #pragma omp critical
                    spiked.push_back(i);
                }
            }

            #pragma omp single
            {
                if ( (period >= 0) && (_t == period-1) ) {
                    _t = -1;
                    recompute_spike_times(false);   // don't reset _t
                }

                // advance to next time step
                _t++;
            }
        }
"""

    def _generate_cuda(self):
        """
        Code generation for the CUDA paradigm.

        As the spike time generation is not a very compute intensive step but
        requires dynamic data structures, we don't implement it on the CUDA
        devices for now. Consequently, we use the CPU side implementation and
        transfer after computation the results to the GPU.
        """
        # generate the update kernel for host-side
        self._generate_st()

        # Maybe not the most elegant solution, but it works (HD: 14th Feb. 2025)
        part1 = self._specific_template["wrapper"].split("// Other methods")[0]
        part2 = self._specific_template["wrapper"].split("// Other methods")[1]
        self._specific_template["wrapper"] = part1
        self._specific_template["wrapper"] += f"""
        // Trigger host-to-device transfer
        .def_rw("r_host_to_device", &PopStruct{self.id}::r_host_to_device)

        // Other methods"""
        self._specific_template["wrapper"] += part2

        # attach transfer of spiked array to gpu
        # IMPORTANT: the outside transfer is necessary.
        # Otherwise, previous spike counts will be not reseted.
        self._specific_template["update_variables"] += """
        if ( _active ) {
            // Update Spike Count on GPU
            spike_count = spiked.size();
            cudaMemcpy( gpu_spike_count, &spike_count, sizeof(unsigned int), cudaMemcpyHostToDevice);

            // Transfer generated spikes to GPU
            if( spike_count > 0 ) {
                cudaMemcpy( gpu_spiked, spiked.data(), spike_count * sizeof(int), cudaMemcpyHostToDevice);
            }
        }
        """

        # overwrite default code generation for neural update
        self._specific_template["update_variable_body"] = ""
        self._specific_template["update_variable_invoke"] = ""
        self._specific_template["update_variable_header"] = ""
        self._specific_template["update_variable_call"] = """
    // host side update of neurons
    pop%(id)s->update();
""" % {"id": self.id}

        # overwrite default code generation for spike gather
        self._specific_template["spike_gather_body"] = ""
        self._specific_template["spike_gather_invoke"] = ""
        self._specific_template["spike_gather_header"] = ""
        self._specific_template["spike_gather_call"] = ""
