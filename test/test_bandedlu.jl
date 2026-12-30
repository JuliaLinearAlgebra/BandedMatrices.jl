module TestBandedLU

using BandedMatrices, LinearAlgebra, Test, Random
import BandedMatrices: _BandedMatrix

# set prng to some value that avoids test failure
Random.seed!(0)
struct _foo <: Number end


@testset "Banded A\\b" begin
    @testset "banded" begin
        A = brand(5, 1, 1)
        b = Float64[1, 2, 3, 4, 5]

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        @test Af\bf ≈ A\b

        # check A\b has not overwritten b, but has made a copy
        @test b == [1, 2, 3, 4, 5]
    end

    @testset "advanced interface" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)
        L,U,p = lu(A)
        Lf,Uf,pf = lu(Af)
        @test L ≈ Lf # storage format is different
        @test U ≈ Uf
        @test p ≈ pf
        lua = lu(A)
        @test lu(lua) === lua
        @test Factorization{Float64}(lua) === lua
        @test Matrix(Factorization{Float32}(lua)) ≈ convert(Matrix{Float32}, Af)
        @test Matrix(copy(lua)) ≈ Af
        @test issuccess(lua)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf ≈ lu(A)\copy(b)
        @test Af\bf ≈ ldiv!(A, copy(b))
        @test Af\bf ≈ ldiv!(lu(A), copy(b))
        @test transpose(Af)\bf ≈ transpose(lu(A))\copy(b)
        @test adjoint(Af)\bf ≈ adjoint(lu(A))\copy(b)
    end

    @testset "conversion of inputs if needed" begin
        # factorisation performs conversion
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        @test eltype(lu(Ai)) == Float64

        # no op
        Af = _BandedMatrix(rand(Float32, 3, 5), 5, 1, 1)
        @test eltype(lu(Af)) == Float32

        # linear systems of integer data imply promotion
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        bi = collect(1:5)
        @test eltype(Ai\bi) == Float64
        # this code                     ≈ julia base
        @test Ai\bi                     ≈ Matrix(Ai)\copy(bi)
        @test lu(Ai)\bi             ≈ Matrix(Ai)\copy(bi)

        # check A\b makes a copy of b
        Ai = _BandedMatrix(rand(1:10, 3, 5), 5, 1, 1)
        bi = collect(1:5)
        Ai\bi
        @test bi == [1, 2, 3, 4, 5]
    end

    @testset "matrix must be square error" begin
        for (n, m) in zip([7, 5], [5, 7])
            A = brand(m, n, 1, 1)
            b = rand(m)
            @test_throws DimensionMismatch lu(A)\b
            @test_throws DimensionMismatch ldiv!(A, b)
            @test_throws DimensionMismatch ldiv!(lu(A), b)
        end
    end

    @testset "transposed algorithm" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af'\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
    end

    @testset "complex input" begin
        # banded
        A = brand(5, 1, 1) + brand(5, 1, 1)*im
        b = rand(5) + rand(5)*im

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf  ≈ A\copy(b)
        @test Af\bf  ≈ lu(A)\copy(b)
        @test Af'\bf ≈ A'\copy(b)
        @test Af'\bf ≈ lu(A')\copy(b)
        @test Af\bf  ≈ ldiv!(lu(A),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
        @test transpose(Af)\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test adjoint(Af)\bf ≈ ldiv!(lu(A'), copy(b))
        @test adjoint(Af)\bf ≈ ldiv!(lu(A)', copy(b))
    end

    @testset "multiple rhs" begin
        # banded
        A = brand(5, 1, 1)
        b = rand(5, 10)

        # dense storage
        Af = Matrix(A)
        bf = copy(b)

        # note lu makes copies; these need revision
        # once the lapack storage is built in to a BandedMatrix
        @test Af\bf  ≈ A\copy(b)
        @test Af\bf  ≈ lu(A)\copy(b)
        @test Af'\bf ≈ A'\copy(b)
        @test Af'\bf ≈ lu(A')\copy(b)
        @test Af\bf  ≈ ldiv!(lu(A),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
        @test Af'\bf ≈ ldiv!(transpose(lu(A)),  copy(b))
        @test Af'\bf ≈ ldiv!(lu(A'), copy(b))
    end

    @testset "properties of factorisation" begin
        BLU = lu(brand(5, 4, 1, 1))
        @test size(BLU) == (5, 4)
        @test size(BLU, 1) == 5
        @test size(BLU, 2) == 4
        @test size(BLU, 3) == 1
        @test_throws BoundsError size(BLU, -1)
        @test_throws BoundsError size(BLU,  0)
    end

    @testset "element types LAPACK does not take (#121)" begin
        A = BandedMatrix{BigFloat}(brand(5, 5, 1, 2) + 5I)
        b = BigFloat[1:5;]
        @test A \ b ≈ Matrix(A) \ b
        @test_throws ArgumentError lu(A)
        @test_throws ArgumentError lu!(brand(5, 5, 1, 2), Val(false))
    end

    @testset "zero matrix" begin
        for A in (BandedMatrix{Float64}(undef, (0,0), (1,1)),
                  BandedMatrix{Float64}(undef, (0,3), (1,1)),
                  BandedMatrix{Float64}(undef, (0,0), (-1,-2)))
            @test lu(A).factors == zeros(size(A)...)
            @test lu(A) \ zeros(0) == zeros(0)
        end
    end

    @testset "Symmetric and Hermitian (ArrayLayouts.jl#243)" begin
        A = brand(10, 10, 2, 2) + 10I
        b = randn(10)
        for S in (Symmetric(A), Symmetric(A, :L), Hermitian(A), Hermitian(A, :L),
                  Hermitian(BandedMatrix(complex.(A, brand(10, 10, 2, 2)))))
            F = lu(S)
            @test F isa BandedMatrices.BandedLU
            eltype(S) <: Real && @test F.L * F.U ≈ F.P * Matrix(S)
            @test F \ b ≈ Matrix(S) \ b
        end
    end

    @testset "lu! with a pivoting strategy (OrdinaryDiffEq.jl#5616)" begin
        @testset "$T ($m, $n) bandwidths ($l, $u)" for T in (Int, Float32, Float64, ComplexF64),
                (m,n,l,u) in ((6,6,1,1), (6,6,2,1), (6,6,0,2), (6,4,1,2), (4,6,2,1), (5,5,-1,2), (5,5,2,-1), (0,0,1,1))
            A = BandedMatrix{T}(T <: Int ? rand(-9:9, m, n) : rand(T, m, n), (l,u))
            Ac = copy(A)
            D = lu(Matrix{float(T)}(A); check=false)
            F = lu!(A, RowMaximum(); check=false)
            @test A == Ac
            @test F isa BandedMatrices.BandedLU{float(T)}
            @test issuccess(F) == issuccess(D)
            @test F.p == D.p
            @test F.U ≈ D.U
            if m == n && issuccess(D)
                b = rand(float(T), m)
                T <: Real && @test F.L ≈ D.L
                @test F \ b ≈ Matrix(A) \ b
            end
        end

        A = brand(8, 8, 2, 1)
        # the type a solver cache preallocates from a prototype
        @test (@inferred lu!(copy(A), RowMaximum())) isa typeof(lu(similar(A, 0, 0)))

        @testset "views, Symmetric and Hermitian, $T" for T in (Float64, ComplexF64)
            P = BandedMatrix{T}(rand(T, 8, 8), (2,1))
            r, v = 2:7, [1,3,4,6]
            for wrap in (identity, P -> view(P, r, r), P -> view(P, 2:8, r), P -> view(P, v, v),
                         Symmetric, P -> Symmetric(P, :L), Hermitian, P -> Hermitian(P, :L),
                         P -> Symmetric(view(P, r, r)), P -> Symmetric(view(P, r, r), :L),
                         P -> Hermitian(view(P, r, r)), P -> Hermitian(view(P, r, r), :L),
                         P -> Symmetric(view(P, v, v)), P -> Hermitian(view(P, v, v)))
                B = copy(P)
                W = wrap(B)
                D = lu(Matrix(W))
                F = lu!(W, RowMaximum())
                @test B == P
                @test F.p == D.p
                @test F.U ≈ D.U
            end
        end

        @testset "non-finite entries, $bad" for bad in (NaN, Inf, -Inf, complex(1.0, NaN))
            N = BandedMatrix(0 => [bad, one(bad)])
            for W in (N, view(N, 1:2, 1:2), Hermitian(complex(N), :U), Symmetric(N))
                all(isfinite, Matrix(W)) && continue # Hermitian drops the imaginary part of the diagonal
                # the dense reference only takes `allowsingular` from Julia 1.11
                @test_throws ArgumentError lu!(Matrix(W), RowMaximum())
                for allowsingular in (false, true)
                    @test_throws ArgumentError lu!(copy(W), RowMaximum(); allowsingular)
                end
                @test lu!(copy(W), RowMaximum(); check=false) isa BandedMatrices.BandedLU
            end
            # entries of the data outside the matrix are not looked at
            C = brand(4, 4, 1, 1)
            C.data[1,1] = C.data[end,end] = real(bad)
            @test issuccess(lu!(C, RowMaximum()))
        end

        @testset "singular" begin
            S = BandedMatrix(0 => [1.0, 0, 1, 1], 1 => zeros(3))
            @test_throws SingularException lu!(copy(S), RowMaximum())
            @test !issuccess(lu!(copy(S), RowMaximum(); check=false))
            @test !issuccess(lu!(copy(S), RowMaximum(); allowsingular=true))
        end

        @testset "unsupported" begin
            for pivot in (NoPivot(), LinearAlgebra.RowNonZero()), W in (copy(A), view(copy(A), 1:8, 1:8), Symmetric(A))
                @test_throws ArgumentError lu!(W, pivot)
            end
            @test_throws ArgumentError lu!(BandedMatrix{BigFloat}(A), RowMaximum())
        end
    end
end

end # module
