
function banded_chol!(::BandedColumns{DenseColumnMajor},
                       A::AbstractMatrix{T}, ::Type{UpperTriangular}) where T<:BlasFloat
    _, info = pbtrf!('U', size(A, 1), bandwidth(A,2), bandeddata(A))
    UpperTriangular(A), info
end

function banded_chol!(::BandedColumns{DenseColumnMajor},
                      A::AbstractMatrix{T}, ::Type{LowerTriangular}) where T<:BlasFloat
    # LAPACK expects the diagonal in the first row of the band storage for 'L',
    # so skip any stored upper bands
    _, info = pbtrf!('L', size(A, 1), bandwidth(A,1), bandeddata(LowerTriangular(A)))
    LowerTriangular(A), info
end

## Non BLAS/LAPACK element types (generic)
function banded_chol!(_, A::AbstractMatrix, ::Type{UpperTriangular})
    require_one_based_indexing(A)
    n = checksquare(A)
    u = bandwidth(A,2)
    @inbounds begin
        for k = 1:n
            for i = max(1,k-u):k - 1
                A[k,k] -= A[i,k]'A[i,k]
            end
            Akk, info = _chol!(A[k,k], UpperTriangular)
            if info != 0
                return UpperTriangular(A), info
            end
            A[k,k] = Akk
            AkkInv = inv(copy(Akk'))
            for j = k + 1:min(k+u,n)
                for i = max(1,j-u):k - 1
                    A[k,j] -= A[i,k]'A[i,j]
                end
                A[k,j] = AkkInv*A[k,j]
            end
        end
    end
    return UpperTriangular(A), convert(BlasInt, 0)
end
function banded_chol!(_, A::AbstractMatrix, ::Type{LowerTriangular})
    require_one_based_indexing(A)
    n = checksquare(A)
    l = bandwidth(A,1)
    @inbounds begin
        for k = 1:n
            for i = max(1,k-l):k - 1
                A[k,k] -= A[k,i]*A[k,i]'
            end
            Akk, info = _chol!(A[k,k], LowerTriangular)
            if info != 0
                return LowerTriangular(A), info
            end
            A[k,k] = Akk
            AkkInv = inv(Akk)
            for j = max(1,k-l):k - 1
                @simd for i = k + 1:min(n,j+l)
                    A[i,k] -= A[i,j]*A[k,j]'
                end
            end
            for i = k + 1:min(n,k+l)
                A[i,k] *= AkkInv'
            end
        end
     end
    return LowerTriangular(A), convert(BlasInt, 0)
end

banded_chol!(A, ::Type{T}) where T = banded_chol!(MemoryLayout(typeof(A)), A, T)
_chol!(A::AbstractBandedMatrix, ::Type{UpperTriangular}) = banded_chol!(A, UpperTriangular)
_chol!(A::AbstractBandedMatrix, ::Type{LowerTriangular}) = banded_chol!(A, LowerTriangular)

function _ldiv!(::BandedColumns{DenseColumnMajor}, ::AbstractStridedLayout,
                A::Cholesky{T}, B::AbstractVecOrMat{T}) where T<:BlasFloat
    if A.uplo == 'U'
        pbtrs!('U', size(A, 1), bandwidth(A.factors,2), bandeddata(A.factors), B)
    else
        pbtrs!('L', size(A, 1), bandwidth(A.factors,1), bandeddata(LowerTriangular(A.factors)), B)
    end
    B
end

function _ldiv!(::AbstractBandedLayout, _, C::Cholesky, B::AbstractMatrix)
    if C.uplo == 'L'
        return ldiv!(adjoint(LowerTriangular(C.factors)), ldiv!(LowerTriangular(C.factors), B))
    else
        return ldiv!(UpperTriangular(C.factors), ldiv!(adjoint(UpperTriangular(C.factors)), B))
    end
end

ldiv!(A::Cholesky{T,<:AbstractBandedMatrix}, B::StridedVecOrMat{T}) where T<:BlasFloat =
    _ldiv!(MemoryLayout(typeof(A.factors)), MemoryLayout(typeof(B)), A, B)


# lmul!: B ← A*B where A = U'U or A = LL'
function banded_chol_lmul!(::BandedColumns{DenseColumnMajor}, ::AbstractStridedLayout,
                           C::Cholesky{T}, B::AbstractVecOrMat{T}) where T<:BlasFloat
    F = C.factors
    n = size(F, 1)
    size(B, 1) == n || throw(DimensionMismatch(LazyString("right hand side B needs first dimension of size ", n, ", has size ", size(B, 1))))
    if C.uplo == 'U'
        u = bandwidth(F, 2)
        D = bandeddata(UpperTriangular(F))
        for j in axes(B, 2)
            b = view(B, :, j)
            tbmv!('U', 'N', 'N', n, u, D, b)
            tbmv!('U', 'C', 'N', n, u, D, b)
        end
    else
        l = bandwidth(F, 1)
        D = bandeddata(LowerTriangular(F))
        for j in axes(B, 2)
            b = view(B, :, j)
            tbmv!('L', 'C', 'N', n, l, D, b)
            tbmv!('L', 'N', 'N', n, l, D, b)
        end
    end
    B
end

function banded_chol_lmul!(_, _, C::Cholesky, B::AbstractVecOrMat)
    if C.uplo == 'U'
        U = UpperTriangular(C.factors)
        lmul!(U', lmul!(U, B))
    else
        L = LowerTriangular(C.factors)
        lmul!(L, lmul!(L', B))
    end
end

lmul!(C::Cholesky{<:Any,<:AbstractBandedMatrix}, B::AbstractVecOrMat) =
    banded_chol_lmul!(MemoryLayout(typeof(C.factors)), MemoryLayout(typeof(B)), C, B)



# For some bizarre reason this isnt in LinearAlgebra
ArrayLayouts._cholesky(::Union{SymmetricLayout{<:AbstractBandedLayout},HermitianLayout{<:AbstractBandedLayout}}, ax, A, ::Val{false}=Val(false); check::Bool = true) =
    cholesky!(cholcopy(A); check = check)

# Only the triangle given by uplo is stored, so that no entries of the factor are left
# undefined (e.g. stored upper bands of Symmetric(M, :L) with BigFloat entries).
function cholcopy(A::RealHermSymComplexHerm{<:Any,<:Union{BandedMatrix,SubArray{<:Number, 2, <:BandedMatrix}}})
    uplo = symmetricuplo(A)
    b = bandwidth(A)
    P = parent(A)
    B = BandedMatrix{LinearAlgebra.choltype(A)}(undef, size(A), uplo == 'U' ? (0, b) : (b, 0))
    for j in axes(B,2), i in colrange(B,j)
        B[i,j] = P[i,j]
    end
    A isa Symmetric ? Symmetric(B, Symbol(uplo)) : Hermitian(B, Symbol(uplo))
end
# cholesky(A::Hermitian{T,<:BandedMatrix{T}},
#     ::Val{false}=Val(false); check::Bool = true) where T = cholesky!(cholcopy(A); check = check)
