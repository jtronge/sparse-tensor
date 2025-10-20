use std::io::BufReader;
use std::fs::File;

pub struct CSF {
}

fn main() {
    let fname = "tensors/nips.tns";
    let file = File::open(fname).expect("failed to open tensor");
    let stream = BufReader::new(file);
    let tensor = sparse_tensor::load_tensor(stream);
    println!("nnz={}", tensor.len());
}

#[cfg(test)]
mod test {
    #[test]
    fn simple() {
        // TODO
    }
}
