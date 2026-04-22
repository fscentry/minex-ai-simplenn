use crate::attributes::{Dataset, Params};
mod attributes;
mod simple_neuron;

pub fn run() {
    /*
     * weight is initial value weight ( -1 - 1)
     * bias is initial value bias ( -1 - 1 )
     * threshold is threshold that decide action ( 0 - 1 )
     * learning rate is how fast its learning ( 0 - 1 )
     */
    let params = Params::init(0.1, 0.5, -0.682, 0.617);
    let data = Dataset::init(0.1, 0.0);
    simple_neuron::main_calculation(&data, &params);
}

#[cfg(test)]
mod tests {
    use crate::attributes::{Dataset, Params};
    use crate::simple_neuron;

    #[test]
    fn it_works() {
        let params = Params::init(0.1, 0.5, -0.782, 0.717);
        let data = Dataset::init(0.8, 0.0);
        let sum = simple_neuron::main_calculation(&data, &params);

        assert_eq!(sum.weight, -0.8641487435392718);
        assert_eq!(sum.bias, 0.634851256460728);
    }
}
