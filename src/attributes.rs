
#[derive(Debug)]
pub struct Dataset{
    pub input: f64,
    pub actual_action : f64
}

impl Dataset{
    pub fn init(input:f64, actual_action : f64) -> Self{
        Self{input, actual_action}
    }
}

#[derive(Debug)]
pub struct Params{
    pub learning_rate : f64,
    pub threshold : f64,
    pub weight : f64,
    pub bias : f64,
}
impl Params{
    pub fn init(learning_rate: f64, threshold: f64,weight: f64, bias: f64) -> Self{
        Self{learning_rate, threshold, weight, bias }
    }
}