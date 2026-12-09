struct Matrix{
rows:usize,
cols:usize,
data:Vec<f32>,
}
impl Matrix{
fn new(rows:usize,cols:usize)->Self{
Matrix { rows, cols, data:vec![0.0;rows*cols], }
}
fn get(&self,r:usize,c:usize)->f32{
let idx = r*self.cols + c;
self.data[idx]
}
fn set(&mut self,r:usize,c:usize,val:f32){
let idx = r*self.cols + c;
self.data[idx] = val;
}
fn matmul(&self,other:&Matrix)->Matrix{
let mut result = Matrix::new(self.rows,other.cols);
for i in 0..self.rows{
    for k in 0..self.cols{
        let a = self.get(i,k);
        for j in 0..other.cols{
            let current = result.get(i,j);
            let b = other.get(k,j);
            result.set(i ,j , current + a*b);
        }
    }
}
result
}
fn matmul_into(&self,other:&Matrix,z:&mut Matrix){
    assert_eq!(self.cols,other.rows);
    assert_eq!(self.rows,z.rows);
    assert_eq!(other.cols,z.cols);
    for i in 0..self.rows{
        for k in 0..self.cols{
            let a = self.data[i*self.cols + k];
            for j in 0..other.cols{
                let b = other.data[k*other.cols + j];
                z.data[i*other.cols + j] = z.data[i*other.cols + j] + a*b;
            }
        }
    }
}
fn tiled_matmul(&self,other:&Matrix,z:&mut Matrix,tile:usize){
    assert_eq!(self.cols,other.rows);
    assert_eq!(self.rows,z.rows);
    assert_eq!(other.cols,z.cols);
    for ii in (0..self.rows).step_by(tile){
        let i_max = (ii + tile).min(self.rows);
        for kk in (0..self.cols).step_by(tile){
            let k_max = (kk + tile).min(self.cols);
            for jj in (0..other.cols).step_by(tile){
                let j_max = (jj + tile).min(other.cols);

                for i in ii..i_max{
                    for k in kk..k_max{
                        let a = self.data[i*self.cols + k];
                        let b = &other.data[k*other.cols + jj..k*other.cols + j_max];
                        let z_slice = &mut z.data[i*z.cols + jj..i*z.cols + j_max];
                        for (z_elem,&b_elem) in z_slice.iter_mut().zip(b.iter()){
                             *z_elem += a*b_elem;
                        }

                    }
                }
            }
        }
    }
}
fn scalar(&mut self,val:f32){
for i in 0..self.data.len(){
    self.data[i]+=val;
}}
fn add_bias(&mut self,other:&Matrix){
    for i in 0..self.rows{
        for j in 0..other.data.len(){
            self.data[i*self.cols+j]+=other.data[j];

        }
    }
}
fn mul(&mut self,val:f32){
    for i in 0..self.data.len(){
        self.data[i]*=val;
    }
}
fn div(&mut self,val:f32){
    for i in 0..self.data.len(){
        self.data[i]/=val;
    }
}
fn sub(&mut self,other:&Matrix)->Matrix{
    let mut z = Matrix::new(self.rows,self.cols);
for i in 0..self.data.len(){
    z.data[i] = self.data[i] - other.data[i]
}
z
}
fn sub_into(&mut self,other:&Matrix){
    for i in 0..self.data.len(){
        self.data[i] -= other.data[i]
    }
}
fn t(&self)->Matrix{
let mut z = Matrix::new(self.cols,self.rows);
for i in 0..self.rows{
    for j in 0..self.cols{
        z.data[j*self.rows + i] = self.data[i*self.cols + j];
    }

}z}
fn collapse(&self)->Matrix{
    let mut z = Matrix::new(1,self.cols);
for i in 0..self.cols{
    for j in 0..self.rows{
        z.data[j]+= self.data[j*self.rows + i];
    }
}
z
}

}


fn main(){
let mut x = Matrix::new(1,5);
let mut y = Matrix::new(1,5);
x.set(0,0,1.0);
x.set(0,1,2.0);
x.set(0,2,3.0);
x.set(0,3,4.0);
x.set(0,4,5.0);
y.set(0,0,2.0);
y.set(0,1,4.0);
y.set(0,2,6.0);
y.set(0,3,8.0);
y.set(0,4,10.0);

let mut w = Matrix::new(5,5);
let mut b = Matrix::new(1,5);
w.scalar(3.0);
b.scalar(2.0);
for i in 0..100{
let mut y_pred = x.matmul(&w);
y_pred.add_bias(&b);
let mut error = y_pred.sub(&y);
error.mul(2.0);
let mut w_error = (x.t()).matmul(&error);
w_error.mul(0.01);
error.mul(0.01);
let b_error = error.collapse();
w.sub_into(&w_error);
b.sub_into(&b_error);
if i == 99{
let h = y_pred.get(0,3);
println!("{h}");
}
}

}
