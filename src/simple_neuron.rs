use crate::attributes::{Dataset, Params};

const EULER: f64 = 2.718;
pub fn main_calculation(dataset: &Dataset, params: &Params) -> Params {
    println!("{:?}", dataset);
    println!("{:?}", params);
    /*
     * x = input
     * w = weight
     * b = bias
     * e = euler/EULER
     * t = threshold
     * n = learning rate
     */

    let mut weight = params.weight;
    let mut bias = params.bias;

    let mut res = process(&dataset.input, weight, bias, EULER);
    // check the result with threshold
    let mut action = check_action(res, params.threshold);
    println!(
        "epoch 1 Prediction Action = {}, Actual Action {}",
        action, &dataset.actual_action
    );

    //check actual with prediction if not match change weight and bias
    if action != dataset.actual_action{
        println!("\nAction Wrong, Adjust value Weight and Bias!\n");
    }
    let mut i = 1;
    while action != dataset.actual_action {
        let new_weight = fixing_weight(
            res,
            &dataset.actual_action,
            weight,
            &params.learning_rate,
            dataset.input,
        );
        let new_bias = fixing_bias(
            res,
            &dataset.actual_action,
            bias,
            &params.learning_rate,
            dataset.input,
        );
        /*update weight and bias*/
        weight = new_weight;
        bias = new_bias;

        res = process(&dataset.input, weight, bias, EULER);
        // check the result with threshold
        action = check_action(res, params.threshold);
        i += 1;
        if action == dataset.actual_action {
            println!("------------------------------------");
            println!("Found !, new weight {}, new bias {}", weight, bias);
            println!(
                "Prediction Action = {}, Actual Action {}",
                action, &dataset.actual_action
            );
            break;
        }
        println!(
            "epoch {} weight {}, bias {} | Actual {} Prediction {}",
            i, weight, bias, dataset.actual_action, action
        );

    }

    Params::init(params.learning_rate, params.threshold, weight, bias)
}
fn process(input: &f64, weight: f64, bias: f64, euler: f64) -> f64 {
    let sum = summation(input, weight, bias);
    activation(sum, euler)
}
fn summation(x: &f64, w: f64, b: f64) -> f64 {
    // z =(x.w)+b
    (x * w) + b
}
fn activation(sum: f64, euler: f64) -> f64 {
    //σ(z)=1 / 1 + e^−z
    let z = sum * (-1.0);
    let e = euler.powf(z);

    1.0 / (1.0 + e)
}
fn check_action(result: f64, threshold: f64) -> f64 {
    if result < threshold {
        return 0.0;
    }
    1.0
}
fn fixing_weight(predic: f64, target: &f64, w_old: f64, n: &f64, input: f64) -> f64 {
    // Error = prediction − target
    let error = predic - target;
    // W(new) = W(old) - (η⋅Error⋅x)
    let change = n * error * input;
    let update = w_old - change;

    update
}

fn fixing_bias(predic: f64, target: &f64, b_old: f64, n: &f64, input: f64) -> f64 {
    // Error = prediction − target
    let error = predic - target;
    // b(new) = b(old) - (η⋅Error)
    let change = n * error * input;
    let update = b_old - change;

    update
}
