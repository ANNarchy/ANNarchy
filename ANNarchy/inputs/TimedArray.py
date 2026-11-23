"""
:copyright: Copyright 2013 - now, see AUTHORS.
:license: GPLv2, see LICENSE for details.
"""

import numpy as np

from ANNarchy.core.Neuron import Neuron
from ANNarchy.core.Population import Population
from ANNarchy.core.Utils import convert_ms_to_steps, convert_steps_to_ms
from ANNarchy.intern import Messages
from ANNarchy.intern.ConfigManagement import ConfigManager
from ANNarchy.intern.SpecificPopulation import SpecificPopulation


class TimedArray(SpecificPopulation):
    """
    Data structure holding sequential inputs for a rate-coded network.

    The input values are stored in the (recordable) attribute `r`, without any further processing.

    By default, the firing rate of this population will iterate over the different values step by step:

    ```python
    inputs = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        ]
    )

    net = ann.Network()
    inp = net.create(ann.TimedArray(rates=inputs))
    pop = net.create(10, ann.LeakyIntegrator)

    proj = net.connect(inp, pop, 'exc')
    proj.one_to_one(1.0)

    net.compile()

    net.simulate(10.)
    ```

    This creates a population of 10 neurons whose activity will change during the first 10*dt milliseconds of the simulation. After that delay, the last input will be kept (i.e. 1 for the last neuron).

    If you want the TimedArray to "loop" over the different input vectors, you can specify a period for the inputs:

    ```python
    inp = net.create(ann.TimedArray(rates=inputs, period=10.))
    ```

    If the period is smaller than the length of the rates, the last inputs will not be set.

    If you do not want the inputs to be set at every step, but every 10 ms for example, you can use the ``schedule`` argument:

    ```python
    inp = net.create(ann.TimedArray(rates=inputs, schedule=10.))
    ```

    The input [1, 0, 0,...] will stay for 10 ms, then [0, 1, 0, ...] for the next 10 ms, etc...

    If you need a less regular schedule, you can specify it as a list of times, with one time point per input. The list must start with 0:

    ```python
    inp = net.create(ann.TimedArray(rates=inputs, schedule=[0., 10., 20., 50., 60., 100., 110., 150., 160., 200.]))
    ```

    The first input is set at t = 0 ms, the second at t = 10 ms, the third at t = 20 ms, the fourth at t = 50 ms, etc. If the input should be silent at the beginning, add a row of zeros as first input.

    Scheduling can be combined with periodic cycling. Note that you can use the ``reset()`` method to manually reinitialize the TimedArray to its state after `compile()`, times becoming relative to that call:

    ```python
    net.simulate(100.) # ten inputs are shown with a schedule of 10 ms
    inp.reset()
    net.simulate(100.) # the same ten inputs are presented again.
    ```

    The inputs, the schedule and the period can be changed later with the `update()` method.

    :param rates: array of firing rates. The first axis corresponds to time, the others to the desired dimensions of the population.
    :param geometry: desired dimensions of the population. This argument will be considered if *rates* is None.
    :param schedule: either a single value or a list of time points where inputs should be set. A list must start with 0 and contain one time point per input. Default: every timestep.
    :param period: time (in ms) after which the sequence of inputs starts again from its beginning, allowing cycling over the inputs. Default: no cycling (-1.).

    """

    def __init__(
        self,
        rates: np.ndarray = None,
        geometry: int|tuple|None = None,
        schedule: float = 0.0,
        period: float = -1.0,
        name: str|None = None,
        copied: bool = False,
        net_id: int = 0,
    ):
        # Sanity check
        if rates is None and geometry is None:
            Messages.error(
                "TimedArray: either *rates* or *geometry* argument must be set."
            )

        if geometry is not None:
            # Convert geometry into tuple for subsequent sanity check
            if isinstance(geometry, int):
                geometry = tuple([geometry])

        # Geometry of the population
        if rates is not None:
            if geometry is None:
                # Sanity check
                if np.any(np.array(rates.shape[1:])==0):
                    Messages.error(
                        f"TimedArray: the 2nd to last dimensions are interpreted as geometry, therefore all dimensions must be greater than 0, but you provided {rates.shape}"
                    )
                geometry = rates.shape[1:]
            else:
                # Sanity check
                if geometry != rates.shape[1:]:
                    Messages.warning(
                        f"TimedArray: mismatch between *rates*={rates.shape} and *geometry*={geometry} dimensions detected."
                    )

        # Create input neuron type
        neuron = Neuron(
            parameters="",
            equations="r = 0.0",
            name="Timed Array",
            description=f"Timed array sets inputs (shape = {geometry}) sequentially with schedule = {schedule} and period = {period}.",
        )

        # Register Population
        super().__init__(
            geometry=geometry, neuron=neuron, name=name, copied=copied, net_id=net_id
        )

        self.init["schedule"] = schedule
        self.init["rates"] = rates
        self.init["period"] = period

        if rates is not None:
            self.update(rates=rates, period=period, schedule=schedule)

    #
    # Special properties
    #

    @property
    def r(self):
        if self.initialized:
            return self._get_cython_attribute("r")
        else:
            Messages.error("Read-out of 'r' is only possible after compile.")

    @r.setter
    def r(self, new_r):
        raise Messages.NoDirectAssignment("TimedArray: The value of r is defined through the `rates` argument.")

    @property
    def schedule(self):
        if self.initialized:
            return convert_steps_to_ms(self.cyInstance.get_schedule(), self.net_id)
        else:
            return self.init["schedule"]

    @schedule.setter
    def schedule(self, value):
        if isinstance(value, list) and value[0] != 0:
            Messages.error("TimedArray: first entry in the schedule list must be 0.")

        if self.initialized:
            val_int = convert_ms_to_steps(np.atleast_1d(value), self.net_id)
            self.cyInstance.set_schedule(val_int)
        else:
            self.init["schedule"] = value

    @property
    def rates(self):
        if self.initialized:
            if len(self.geometry) > 1:
                # unflatten the data
                flat_values = self.cyInstance.get_rates()
                values = np.zeros(tuple([len(self.schedule)] + list(self.geometry)))
                for x in range(len(self.schedule)):
                    values[x] = np.reshape(flat_values[x], self.geometry)
                return values
            else:
                return self.cyInstance.get_rates()
        else:
            return self.init["rates"]

    @rates.setter
    def rates(self, value):
        if self.initialized:
            if value is None:
                return  # nothing to do

            if len(value.shape) > 2:
                if value.shape[1:] != self.geometry:
                    Messages.error(
                        "TimedArray: mismatch between *rates* argument (",
                        value.shape[1:],
                        ") and stored geometry (",
                        self.geometry,
                        ").",
                    )

                # we need to flatten the provided data
                flat_values = value.reshape((value.shape[0], self.size))
                self.cyInstance.set_rates(flat_values)
            else:
                self.cyInstance.set_rates(value)
        else:
            self.init["rates"] = value

    @property
    def period(self):
        if self.initialized:
            return convert_steps_to_ms(self.cyInstance.get_period(), self.net_id)
        else:
            return self.init["period"]

    @period.setter
    def period(self, value):
        if self.initialized:
            self.cyInstance.set_period(convert_ms_to_steps(value, self.net_id))
        else:
            self.init["period"] = value

    #
    # User-interface
    #

    def update(
        self,
        rates: np.ndarray,
        schedule: float | None = None,
        period: float | None = None,
        reset: bool = True
    ) -> None:
        """
        Set a new array of inputs.

        The first axis corresponds to time, the others to the desired dimensions of the population. Note, the
        geometry is set during construction phase of the object.

        Example:

        Set an input for the next 10 time steps:

        ```python
        inp = net.create(ann.TimedArray(rates=inputs_a)) # inputs_a shape = (10, N)
        ```

        Simulate for 5 ms (dt = 1 ms, using inputs_a[0] to inputs_a[4]):

        ```python
        net.simulate(5.)
        ```

        Now either update the TimedArray with new inputs for **the next** 10 time steps and reset the internal timers, which is the default (the next input will be inputs_b[0]):

        ```python
        inp.update(rates=inputs_b) # inputs_b shape = (10, N)
        ```

        Or update the TimedArray with new inputs for 10 time steps, without resetting the internal timers (the next input will be inputs_b[5]):

        ```python
        inp.update(rates=inputs_b, reset=False) # inputs_b shape = (10, N)
        ```

        The schedule and period parameters can be redefined at the same time, e.g. providing input for the next 20 ms with a schedule of 2 ms and afterwards cycling over this input:

        ```python
        inp.update(rates=inputs_b, schedule=2., period=20.) # inputs_b shape = (10, N)
        ```

        :param rates: array of firing rates. The first axis corresponds to time, the others to the dimensions of the population.
        :param schedule: either a single value or a list of time points where inputs should be set. A list must start with 0 and contain one time point per input. Default: the current schedule remains.
        :param period: time (in ms) after which the sequence of inputs starts again from its beginning, allowing cycling over the inputs. -1 stops the cycling. Default: the current period remains.
        :param reset: whether to reset the internal timers before updating. If True the simulation will continue with the first elements provided by rates/schedule. If False, the simulation will continue with values of the provided rates/schedule at the position of the current internal timers. Default: True.
        """
        Messages.warning(
            "TimedArray: the default behavior of reset has been changed. More details can be found here: https://github.com/ANNarchy/ANNarchy/issues/47."
        )

        # Convert list[list|np.array] -> np.array
        if isinstance(rates, list):
            rates = np.array(rates)

        # Sanity check: first dimension can not be empty, other dimensions should equal geometry
        if rates.shape[0] == 0:
            Messages.error(
                "TimedArray: the first dimension of the rates array should be larger than 0."
            )
        if self.geometry != rates.shape[1:]:
            Messages.error(
                f"TimedArray: mismatch between shape of given rates={rates.shape} (i.e., geometry={rates.shape[1:]}) and expected geometry={self.geometry}."
            )

        # If period or schedule not provided, use the existing ones
        if schedule is None:
            schedule = self.schedule

        if period is None:
            period = self.period

        # before update reset the internal timers
        if self.initialized and reset:
            self.reset()

        # Check the schedule
        if isinstance(schedule, (int, float)):
            # schedule step size must be at least one step
            if float(schedule) <= 0.0:
                schedule = ConfigManager().get("dt", self.net_id)

            tmp = [float(schedule * i) for i in range(rates.shape[0])]
            if not np.allclose(tmp, self.schedule):
                if self.initialized and reset:
                    self.reset()
            self.schedule = tmp

        elif len(schedule)==1:
            # schedule step size must be at least one step
            if float(schedule[0]) <= 0.0:
                schedule = ConfigManager().get("dt", self.net_id)
            else:
                schedule = schedule[0]

            tmp = [float(schedule * i) for i in range(rates.shape[0])]
            if not np.allclose(tmp, self.schedule):
                if self.initialized and reset:
                    self.reset()
            self.schedule = tmp

        else:
            if not np.allclose(schedule, self.schedule):
                if self.initialized and reset:
                    self.reset()
            self.schedule = schedule

        if len(self.schedule) > rates.shape[0]:
            Messages.error(
                "TimedArray: the length of the schedule parameter cannot exceed the first dimension of the rates parameter."
            )

        if len(self.schedule) < rates.shape[0]:
            Messages.warning(
                "TimedArray: the length of the schedule parameter is smaller than the first dimension of the rates parameter (more data than time points). Make sure it is what you expect."
            )

        self.rates = np.array(rates)
        self.period = period

    def reset(self, attributes: list|None = None) -> None:
        """
        Resets all parameters and variables of the population to the value they had before the call to `net.compile()`.

        :param attributes: list of attributes (parameter or variable) which should be reinitialized. Default: all attributes.
        """
        # Sanity check
        if self.init["rates"] is None:
            Messages.warning("TimedArray - reset: `rates` should be initialized during construction or by calling `update` before `compile`.")

        # Reset other properties
        super().reset(attributes)

    #
    # Internal API
    #

    def _copy(self, net_id=None):
        "Returns a copy of the population when creating networks."
        return TimedArray(
            rates=self.rates,
            geometry=self.geometry,
            schedule=self.schedule,
            period=self.period,
            name=self.name,
            copied=True,
            net_id=self.net_id if net_id is None else net_id,
        )

    def _instantiate(self, module):
        # Create the Cython instance
        self.cyInstance = getattr(module, self.class_name + "_wrapper")(
            self.size, self.max_delay
        )

    #
    # Code generation
    #

    def _generate(self):
        # calls the required _generate_[paradigm]
        super()._generate()

        # CUDA requires extra accessors for HtoD / DtoH - transfers
        used_cuda = ConfigManager().get("paradigm", self.net_id) == "cuda"
        cuda_acc = (
            f'.def_rw("r_host_to_device", &PopStruct{self.id}::r_host_to_device)\n'
            if used_cuda
            else ""
        )
        cuda_acc += (
            f'\t\t.def("host_to_device", &PopStruct{self.id}::device_to_host)\n'
            if used_cuda
            else ""
        )
        cuda_acc += (
            f'\t\t.def("device_to_host", &PopStruct{self.id}::device_to_host)\n'
            if used_cuda
            else ""
        )

        # Nanobind wrapper is almost the same for all paradigms.
        self._specific_template["wrapper"] = f"""
    // TimedArray
    nanobind::class_<PopStruct{self.id}>(m, "pop{self.id}_wrapper")
        // Constructor
        .def(nanobind::init<int, int>())

        // Common attributes
        .def_rw("size", &PopStruct{self.id}::size)
        .def_rw("max_delay", &PopStruct{self.id}::max_delay)

        // Access currently set vector
        .def_rw("r", &PopStruct{self.id}::r)
        {cuda_acc}

        // Access buffer attributes
        .def("set_schedule", &PopStruct{self.id}::set_schedule)
        .def("get_schedule", &PopStruct{self.id}::get_schedule)

        .def("set_rates", &PopStruct{self.id}::set_buffer)
        .def("get_rates", &PopStruct{self.id}::get_buffer)

        .def("set_period", &PopStruct{self.id}::set_period)
        .def("get_period", &PopStruct{self.id}::get_period)

        // Other methods
        .def("activate", &PopStruct{self.id}::set_active)
        .def("reset", &PopStruct{self.id}::reset)
        .def("size_in_bytes", &PopStruct{self.id}::size_in_bytes)
        .def("clear", &PopStruct{self.id}::clear);

"""

    def _generate_st(self):
        """
        adjust code templates for the specific population for single thread and openMP.
        """
        self._specific_template["declare_additional"] = """
    // Custom local parameters of a TimedArray
    std::vector< int > _schedule; // List of times where new inputs should be set
    std::vector< std::vector< %(float_prec)s > > _buffer; // buffer holding the data
    int _period; // Period of cycling
    long int _t; // Internal time
    int _block; // Internal block when inputs are set not at each step
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["access_additional"] = """
    // Custom local parameters of a TimedArray
    void set_schedule(std::vector<int> schedule) { _schedule = schedule; }
    std::vector<int> get_schedule() { return _schedule; }
    void set_buffer(std::vector< std::vector< %(float_prec)s > > buffer) {
        assert(!buffer.empty());

        _buffer = buffer;
        if (_schedule[_block] > _t)
            r = _buffer[_block-1];
        else
            r = _buffer[_block];
    }
    std::vector< std::vector< %(float_prec)s > > get_buffer() { return _buffer; }
    void set_period(int period) { _period = period; }
    int get_period() { return _period; }
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["init_additional"] = """
        // Initialize counters
        _t = 0;
        _block = 0;
        _period = -1;
"""

        self._specific_template["reset_additional"] = """
        _t = 0;
        _block = 0;

        r.clear();
        r = std::vector<%(float_prec)s>(size, 0.0);
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["update_variables"] = """
        if(_active) {
        #ifndef NDEBUG
            std::cout << "TimedArray%(id)s::update() - " << _t << " " << _block<< " " << _schedule[_block] << std::endl;
        #endif

            // Check if it is time to set the input
            if (_t == _schedule[_block]) {
                // sanity check
                if (_buffer.empty()) {
                    std::cerr << "TimedArray: no data being set ..." << std::endl;
                    r = std::vector<%(float_prec)s>(size, 0.0);
                    return;
                }

                // sanity check
                if (_buffer.size() <= _block) {
                    std::cerr << "TimedArray: not enough data being set ..." << std::endl;
                    r = std::vector<%(float_prec)s>(size, 0.0);
                    return;
                }

                // Set the data
                r = _buffer[_block];
                // Move to the next block
                _block++;
                // If was the last block, go back to the first block
                if (_block == _schedule.size()){
                    _block = 0;
                }
            }

            // If the timedarray is periodic, check if we arrive at that point
            if(_period > -1 && (_t == _period-1)){
                // Reset the counters
                _block=0;
                _t = -1;
            }

            // Always increment the internal time
            _t++;

        #ifndef NDEBUG
            std::cout << "TimedArray::update(t="<< t <<") - current buffer (min/max) = [" << *std::min_element(r.begin(), r.end()) << "," << *std::max_element(r.begin(), r.end()) <<  "]" << std::endl;
        #endif
        }
""" % {"id": self.id, "float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["size_in_bytes"] = """
        // schedule
        size_in_bytes += _schedule.capacity() * sizeof(int);

        // buffer
        size_in_bytes += _buffer.capacity() * sizeof(std::vector<%(float_prec)s>);
        for( auto it = _buffer.begin(); it != _buffer.end(); it++ )
            size_in_bytes += it->capacity() * sizeof(%(float_prec)s);
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

    def _generate_omp(self):
        """
        adjust code templates for the specific population for single thread and openMP.
        """
        self._specific_template["declare_additional"] = """
    // Custom local parameters of a TimedArray
    std::vector< int > _schedule; // List of times where new inputs should be set
    std::vector< std::vector< %(float_prec)s > > _buffer; // buffer holding the data
    int _period; // Period of cycling
    long int _t; // Internal time
    int _block; // Internal block when inputs are set not at each step
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["access_additional"] = """
    // Custom local parameters of a TimedArray
    void set_schedule(std::vector<int> schedule) { _schedule = schedule; }
    std::vector<int> get_schedule() { return _schedule; }
    void set_buffer(std::vector< std::vector< %(float_prec)s > > buffer) {
        _buffer = buffer;
        if (_schedule[_block] > _t)
            r = _buffer[_block-1];
        else
            r = _buffer[_block];
    }
    std::vector< std::vector< %(float_prec)s > > get_buffer() { return _buffer; }
    void set_period(int period) { _period = period; }
    int get_period() { return _period; }
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["init_additional"] = """
        // Initialize counters
        _t = 0;
        _block = 0;
        _period = -1;
"""

        self._specific_template["reset_additional"] = """
        _t = 0;
        _block = 0;

        r.clear();
        r = std::vector<%(float_prec)s>(size, 0.0);
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        # HD (28th Jun. 24): contrary to the single-thread codes, where we use 'return' to escape the function
        #                    execution, OpenMP does not allow 'return'/'continue' in the execution block. Therefore,
        #                    we need to use the if-else tree.
        self._specific_template["update_variables"] = """
        if(_active){
            #pragma omp single
            {
            #ifndef NDEBUG
                std::cout << "TimedArray%(id)s::update() - " << _t << " " << _block<< " " << _schedule[_block] << std::endl;
            #endif

                // Check if it is time to set the input
                if (_t == _schedule[_block]) {
                    // sanity check
                    if (_buffer.empty()) {
                        std::cerr << "TimedArray: no data being set ..." << std::endl;
                        r = std::vector<%(float_prec)s>(size, 0.0);
                    }

                    // sanity check
                    else if (_buffer.size() <= _block) {
                        std::cerr << "TimedArray: not enough data being set ..." << std::endl;
                        r = std::vector<%(float_prec)s>(size, 0.0);
                    }

                    // everything appears right, proceed
                    else {
                        // Set the data
                        r = _buffer[_block];
                        // Move to the next block
                        _block++;
                        // If was the last block, go back to the first block
                        if (_block == _schedule.size()){
                            _block = 0;
                        }
                    }
                }

                // If the timedarray is periodic, check if we arrive at that point
                if(_period > -1 && (_t == _period-1)){
                    // Reset the counters
                    _block=0;
                    _t = -1;
                }

                // Always increment the internal time
                _t++;
            }
        }
""" % {"id": self.id, "float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["size_in_bytes"] = """
        // schedule
        size_in_bytes += _schedule.capacity() * sizeof(int);

        // buffer
        size_in_bytes += _buffer.capacity() * sizeof(std::vector<%(float_prec)s>);
        for( auto it = _buffer.begin(); it != _buffer.end(); it++ )
            size_in_bytes += it->capacity() * sizeof(%(float_prec)s);
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

    def _generate_cuda(self):
        """
        adjust code templates for the specific population for single thread and CUDA.
        """

        # Don't allocate/free gpu_r, its just a reference to _gpu_buffer
        self._specific_template["init_parameters_variables"] = """
        r = std::vector<%(float_prec)s>(size, static_cast<%(float_prec)s>(0.0));
        gpu_r = nullptr;    // will be set by update() / set_buffer()
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}
        self._specific_template["clear_container"] = ""

        # Disable write access to gpu_r
        self._specific_template["host_device_transfer"] = ""

        #
        # Code for handling the buffer and schedule parameters
        self._specific_template["declare_additional"] = """
    // Custom local parameter timed array
    std::vector< int > _schedule;
    std::vector< %(float_prec)s* > _gpu_buffer;
    int _period; // Period of cycling
    long int _t; // Internal time
    int _block; // Internal block when inputs are set not at each step
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["access_additional"] = """
    // Custom local parameter timed array
    void set_schedule(std::vector<int> schedule) {
    #ifndef NDEBUG
        std::string arg_str = "";
        for (auto it = schedule.begin(); it != schedule.end(); it++)
            arg_str += std::to_string(*it) + ' ';
        std::cout << "TimedArray%(id)s::set_schedule(schedule=[ " << arg_str << "])" << std::endl;
    #endif
        _schedule = schedule;
    }
    std::vector<int> get_schedule() { return _schedule; }

    void set_buffer(std::vector< std::vector< %(float_prec)s > > buffer) {
    #ifndef NDEBUG
        std::cout << "TimedArray%(id)s::set_buffer(buffer = " << std::to_string(buffer.size()) << " x " << std::to_string(buffer[0].size()) << " container)" << std::endl;
    #endif
        // clear a previous allocated container.
        if ( !_gpu_buffer.empty() ) {
        #ifndef NDEBUG
            std::cout << "  clear previously allocated buffers ..." << std::endl;
        #endif
            for (auto it = _gpu_buffer.begin(); it != _gpu_buffer.begin(); it++) {
                cudaError_t err_on_free = cudaFree(*it);
                if ( err_on_free != cudaSuccess ) {
                    std::cout << "TimedArray%(id)s::set_buffer():" << std::endl;
                    std::cout << "  clearing of previously allocated buffers failed: " << cudaGetErrorString(err_on_free) << std::endl;
                }
            }
            _gpu_buffer.clear();
            _gpu_buffer.shrink_to_fit();
        }

        // abort updating the container if no data is provided.
        if (buffer.empty()) {
            std::cerr << "The buffer provided to TimedArray should not be empty!" << std::endl;
            gpu_r = nullptr;
            _gpu_buffer = _gpu_buffer = std::vector< %(float_prec)s* >();
            return;
        }

        // host holds a set of pointers
        _gpu_buffer = std::vector< %(float_prec)s* >(buffer.size(), nullptr);

        // allocate gpu arrays
        for (int i = 0; i < buffer.size(); i++) {
            assert(buffer[i].size() == size);

            cudaError_t err_transfer_buffer = cudaMalloc((void**)&_gpu_buffer[i], size*sizeof(%(float_prec)s));
            if ( err_transfer_buffer != cudaSuccess ) {
                std::cout << "TimedArray%(id)s::set_buffer():" << std::endl;
                std::cout << "  allocating new buffer arrays failed: " << cudaGetErrorString(err_transfer_buffer) << std::endl;
            }
        }

        // transfer data to device
        for (int i = 0; i < buffer.size(); i++) {
            cudaError_t err_transfer_buffer = cudaMemcpy( _gpu_buffer[i], buffer[i].data(), size*sizeof(%(float_prec)s), cudaMemcpyHostToDevice);
            if ( err_transfer_buffer != cudaSuccess ) {
                std::cout << "TimedArray%(id)s::set_buffer():" << std::endl;
                std::cout << "  copying data to new arrays failed: " << cudaGetErrorString(err_transfer_buffer) << std::endl;
            }
        }

        // set the correct read-out position
        if (_schedule[_block] > _t)
            gpu_r = _gpu_buffer[_block-1];
        else
            gpu_r = _gpu_buffer[_block];

        // Explicitly update read-only r
        cudaMemcpy( r.data(), gpu_r, size*sizeof(double), cudaMemcpyDeviceToHost);
        r_device_to_host = t;

    #ifndef NDEBUG
        std::cout << "TimedArray%(id)s::set_buffer() - current r: [ ";
        for(auto it = r.begin(); it != r.end(); it++)
            std::cout << *it << " ";
        std::cout << "]" << std::endl;
    #endif
    }
    std::vector< std::vector< %(float_prec)s > > get_buffer() {
        std::vector< std::vector< %(float_prec)s > > buffer = std::vector< std::vector< %(float_prec)s > >( _gpu_buffer.size(), std::vector<%(float_prec)s>(size,0.0) );

        auto host_it = buffer.begin();
        auto dev_it = _gpu_buffer.begin();
        for (; host_it < buffer.end(); host_it++, dev_it++) {
            cudaMemcpy( host_it->data(), *dev_it, size*sizeof(%(float_prec)s), cudaMemcpyDeviceToHost );
        }

        return buffer;
    }

    void set_period(int period) {
    #ifndef NDEBUG
        std::cout << "TimedArray%(id)s::set_period(period="<<std::to_string(period)<<")" << std::endl;
    #endif
        _period = period;
    }
    int get_period() { return _period; }
""" % {"id": self.id, "float_prec": ConfigManager().get("precision", self.net_id)}

        self._specific_template["init_additional"] = """
        // counters
        _t = 0;
        _block = 0;
        _period = -1;
"""

        self._specific_template["reset_additional"] = """
        // counters
        _t = 0;
        _block = 0;
        if (!_gpu_buffer.empty())
            gpu_r = _gpu_buffer[0];
"""

        # there is no GPU-side computation
        self._specific_template["update_variable_body"] = ""
        self._specific_template["update_variable_invoke"] = ""
        self._specific_template["update_variable_header"] = ""

        # we switch the GPU buffer which is read out in each time step
        self._specific_template["update_variables"] = """
        if(_active) {
        #ifndef NDEBUG
            std::cout << "TimedArray%(id)s::update() - " << _t << " " << _block<< " " << _schedule[_block] << std::endl;
        #endif
            // Check if it is time to set the input
            if (_t == _schedule[_block]) {
                // sanity check
                if (_gpu_buffer.empty()) {
                    std::cerr << "TimedArray: no data being set ..." << std::endl;
                    gpu_r = _gpu_buffer[0];
                    return;
                }

                // sanity check
                if (_gpu_buffer.size() <= _block) {
                    std::cerr << "TimedArray: not enough data being set ..." << std::endl;
                    gpu_r = _gpu_buffer[0];
                    return;
                }

                // Set the data
                gpu_r = _gpu_buffer[_block];
                // Move to the next block
                _block++;
                // If was the last block, go back to the first block
                if ( _block == _schedule.size() ) {
                    _block = 0;
                }
            }

            // If the timedarray is periodic, check if we arrive at that point
            if( (_period > -1) && (_t == _period-1) ) {
                // Reset the counters
                _block=0;
                _t = -1;
            }

            // Always increment the internal time
            _t++;

        #ifndef NDEBUG
            std::cout << "TimedArray%(id)s::update() - current r: [ ";
            auto tmp = std::vector<double>(size);
            cudaMemcpy( tmp.data(), gpu_r, size*sizeof(double), cudaMemcpyDeviceToHost);
            for(auto it = tmp.begin(); it != tmp.end(); it++)
                std::cout << *it << " ";
            std::cout << "]" << std::endl;
        #endif
        }
""" % {"id": self.id}

        # call the switch of CPU-buffers (host-side)
        self._specific_template["update_variable_call"] = f"""
    // host side update of neurons
    pop{self.id}->update();
"""

        self._specific_template["size_in_bytes"] = """
        // r
        size_in_bytes += sizeof(std::vector<%(float_prec)s>);
        size_in_bytes += r.capacity() * sizeof(%(float_prec)s);

        // schedule
        size_in_bytes += sizeof(std::vector<int>);
        size_in_bytes += _schedule.capacity() * sizeof(int);

        // gpu_buffer
        size_in_bytes += sizeof(std::vector<%(float_prec)s*>);
        size_in_bytes += _gpu_buffer.capacity() * sizeof(%(float_prec)s*);
""" % {"float_prec": ConfigManager().get("precision", self.net_id)}
